"""Structured freight-rate model.

log(rate) = smooth(distance) + equipment + smooth(weight) + market_index
          + drift + weekly level steps + quarter-end ramp x equipment
          + smooth map(location) + city offsets + lane offsets

Everything is linear in its coefficients, so the whole model is ONE ridge regression in which
each block has its own penalty. A penalty is noise variance / effect variance, which makes this
the same estimator as a mixed-effects model: rarely seen lanes shrink towards zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from sklearn.preprocessing import SplineTransformer

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
RAMP_DAYS = 30
EPOCH = pd.Timestamp("2025-01-01")


def quarter_end_ramp(date: pd.Series) -> np.ndarray:
    """0 until 30 days before quarter end, then linear up to 1 on the last day."""
    quarter_end = date.dt.to_period("Q").dt.end_time.dt.normalize()
    days_left = (quarter_end - date).dt.days
    return np.clip(1 - days_left / RAMP_DAYS, 0, None).to_numpy(float)


def _one_hot(values: pd.Series, index: pd.Index) -> sparse.csr_matrix:
    """Unknown categories become an all-zero row, i.e. an offset of exactly zero."""
    code = index.get_indexer(values)
    row = np.flatnonzero(code >= 0)
    return sparse.csr_matrix((np.ones(len(row)), (row, code[row])), shape=(len(values), len(index)))


@dataclass
class RateModel:
    length_scale: float = 8.0      # degrees; smoothness of the location map
    penalty_map: float = 0.5
    penalty_city: float = 20.0
    penalty_lane: float = 1.5
    penalty_step: float = 20.0     # weekly level changes (random walk)
    use_ramp: bool = True          # switched off only for the ablation study
    outlier_cut: float = 0.35      # |log residual|; real noise is ~0.02, corrupt labels > 0.6

    # ---- feature blocks -------------------------------------------------
    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        scale = np.array([1.0, 0.8]) / self.length_scale
        diff = (a[:, None, :] - b[None, :, :]) * scale
        return np.exp(-0.5 * (diff**2).sum(-1))

    def _map_features(self, f: pd.DataFrame, side: str) -> np.ndarray:
        points = f[[f"{side}_lat", f"{side}_lon"]].to_numpy()
        unique, inverse = np.unique(points, axis=0, return_inverse=True)
        k = self._kernel(unique, self.anchors_)
        return linalg.solve_triangular(self.chol_, k.T, lower=True).T[inverse.ravel()]

    def _blocks(self, f: pd.DataFrame) -> list[tuple[sparse.csr_matrix, float]]:
        n = len(f)
        log_distance = np.log(f[["distance"]].to_numpy())
        weight = f[["weight"]].to_numpy() / 1e4
        missing = np.isnan(weight)
        w = self.weight_spline_.transform(np.where(missing, 3.0, weight)) * ~missing
        equipment = np.column_stack([f["equipment"].eq(e) for e in EQUIPMENT]).astype(float)
        days = (f["date"] - EPOCH).dt.days.to_numpy(float)
        ramp = quarter_end_ramp(f["date"])[:, None] * self.use_ramp

        fixed = np.column_stack([
            np.ones(n),
            self.distance_spline_.transform(log_distance),
            w,
            missing,
            equipment,
            f["market_index"].to_numpy() - 1,
            days / 100,
            ramp * equipment,
        ])
        steps = (days[:, None] >= self.step_days_[None, :]).astype(float)
        location = self._map_features(f, "pickup") + self._map_features(f, "delivery")
        lane = f["pickup"] + ">" + f["delivery"]
        return [
            (sparse.csr_matrix(fixed), 1e-4),
            (sparse.csr_matrix(steps), self.penalty_step),
            (sparse.csr_matrix(location), self.penalty_map),
            (_one_hot(f["pickup"], self.pickups_), self.penalty_city),
            (_one_hot(f["delivery"], self.deliveries_), self.penalty_city),
            (_one_hot(lane, self.lanes_), self.penalty_lane),
        ]

    # ---- fitting --------------------------------------------------------
    def fit(self, f: pd.DataFrame, rate: pd.Series) -> "RateModel":
        self.distance_spline_ = SplineTransformer(
            n_knots=6, knots="quantile", extrapolation="linear", include_bias=False
        ).fit(np.log(f[["distance"]].to_numpy()))
        self.weight_spline_ = SplineTransformer(
            n_knots=8, knots="quantile", extrapolation="constant", include_bias=False
        ).fit(f[["weight"]].dropna().to_numpy() / 1e4)

        last_day = (f["date"].max() - EPOCH).days
        # No step in the final week: a level needs at least 7 days of evidence.
        self.step_days_ = np.arange(7, last_day - 6, 7, dtype=float)
        self.anchors_ = np.unique(
            np.vstack([f[[f"{s}_lat", f"{s}_lon"]].to_numpy() for s in ("pickup", "delivery")]), axis=0
        )
        gram = self._kernel(self.anchors_, self.anchors_) + 1e-6 * np.eye(len(self.anchors_))
        self.chol_ = np.linalg.cholesky(gram)
        self.pickups_ = pd.Index(f["pickup"].unique())
        self.deliveries_ = pd.Index(f["delivery"].unique())
        self.lanes_ = pd.Index((f["pickup"] + ">" + f["delivery"]).unique())

        blocks = self._blocks(f)
        X = sparse.hstack([b for b, _ in blocks]).tocsr()
        penalty = np.concatenate([np.full(b.shape[1], p) for b, p in blocks])
        y = np.log(rate.to_numpy(float))

        # Fit, drop labels that are impossible given the features, refit until stable.
        keep = np.ones(len(y), bool)
        for _ in range(6):
            A, b = X[keep], y[keep]
            self.coef_ = linalg.solve(
                (A.T @ A).toarray() + np.diag(penalty), A.T @ b, assume_a="pos"
            )
            updated = np.abs(y - X @ self.coef_) < self.outlier_cut
            if (updated == keep).all():
                break
            keep = updated
        self.inliers_ = keep
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        X = sparse.hstack([b for b, _ in self._blocks(f)]).tocsr()
        return np.exp(X @ self.coef_)
