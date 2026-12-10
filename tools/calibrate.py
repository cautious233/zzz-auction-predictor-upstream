"""Fit the new-wealth venue model from independent, per-game observations.

Input JSONL keys: actual (settled box value), bounds (final pre-bid pair),
colors (visible cell counts), pieces ([r0,c0,r1,c1,grade] rectangles),
settlement_colors (color-cell counts after reveal). A settlement-only row may
omit bounds/colors/pieces. Do not use bids, forecasts or post-reveal colors
as features of a live auction.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auction_predictor.estimate import features, spread_features


def venue_grade_scale(records, cell_prices):
    """Estimate a venue premium after accounting for its settled grade mix."""
    residuals = []
    for row in records:
        cells = row["settlement_colors"]
        value_at_base_rates = sum(cells.get(g, 0) * rate for g, rate in zip("CBASZ", cell_prices))
        if row["actual"] > 0 and value_at_base_rates > 0:
            residuals.append(math.log(row["actual"] / value_at_base_rates))
    n = len(residuals)
    return math.exp(float(np.median(residuals)) * n/(n+1)) if n else 1.0


def calibrate(observations, *, risk=True):
    games = [g for g in observations if g.get("bounds") and g.get("colors")]
    if len(games) < 5:
        raise ValueError("至少需要五局独立的终盘及结算记录")
    y = np.log([g["actual"] / 1e6 for g in games])
    x = np.array([features(g["bounds"], g["colors"]) for g in games])
    dx = x - x.mean(axis=0)
    precision = dx.T @ dx + 4 * np.eye(x.shape[1])
    weights = np.linalg.solve(precision, dx.T @ (y - y.mean()))
    offset = float(y.mean() - weights @ x.mean(axis=0))
    leverage = 1 / len(x) + np.einsum("ij,ji->i", dx, np.linalg.solve(precision, dx.T))
    residual = (y - offset - x @ weights) / (1 - leverage)
    model = {
        "weights": weights.tolist(),
        "offset": offset,
        "scatter": max(0.12, float(np.sqrt(np.mean(residual**2)))),
        "prior_log": float(y.mean()),
        "prior_upper": int(1e6 * math.exp(y.mean() + 3 * y.std())),
    }
    if risk:
        xr = np.array(
            [spread_features(g["bounds"], g["colors"], g["pieces"]) for g in games]
        )
        ratio = np.clip(
            [
                (g["actual"] - g["bounds"][0]) / max(1, g["bounds"][1] - g["bounds"][0])
                for g in games
            ],
            0.01,
            0.99,
        )
        yr = np.log(ratio / (1 - ratio))
        centered = xr - xr.mean(axis=0)
        wr = np.linalg.solve(
            centered.T @ centered + 8 * np.eye(xr.shape[1]),
            centered.T @ (yr - yr.mean()),
        )
        guard = NormalDist().inv_cdf(0.15) * np.std(yr - centered @ wr, ddof=1)
        model.update(
            risk_weights=wr.tolist(),
            risk_lower=float(yr.mean() - wr @ xr.mean(axis=0) + guard),
        )
        shape = xr[:, -2:]
        model.update(
            shape_limit=np.sort(shape, axis=0)[-2].tolist(),
            shape_scale=np.maximum(
                0.25,
                np.quantile(shape, 0.75, axis=0) - np.quantile(shape, 0.25, axis=0),
            ).tolist(),
        )
    revealed = [g for g in observations if g.get("settlement_colors")]
    if revealed:
        cells = np.array(
            [[g["settlement_colors"].get(k, 0) for k in "CBASZ"] for g in revealed],
            float,
        )
        totals = cells.sum(axis=1)
        if len(totals) > 1 and totals.std(ddof=1) > 0:
            model["occupied_cell_prior"] = [len(totals), float(totals.mean()), float(totals.std(ddof=1))]
        cumulative = cells[:, ::-1].cumsum(axis=1)[:, ::-1]
        increments, _ = nnls(
            np.vstack([cumulative, 8 * np.eye(5)]),
            np.r_[[g["actual"] for g in revealed], np.zeros(5)],
        )
        model.update(
            grade_cells=cells.mean(axis=0).tolist(),
            cell_prices=increments.cumsum().tolist(),
        )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = [
        json.loads(s)
        for s in args.observations.read_text(encoding="utf8").splitlines()
        if s.strip()
    ]
    args.output.write_text(
        json.dumps(calibrate(records), indent=2) + "\n", encoding="utf8"
    )
