"""Exact Gamma–Poisson calculation from the initial modeling exercises."""

import pandas as pd


def fit_shared_rate(
    foul_counts: pd.Series,
    prior_shape: float = 20,
    prior_rate: float = 2,
) -> dict[str, float]:
    """Update a Gamma prior using Poisson counts (shape–rate convention)."""
    posterior_shape = prior_shape + foul_counts.sum()
    posterior_rate = prior_rate + len(foul_counts)
    return {
        "shape": float(posterior_shape),
        "rate": float(posterior_rate),
        "mean": float(posterior_shape / posterior_rate),
        "sd": float(posterior_shape**0.5 / posterior_rate),
    }


def add_baseline_predictions(training, predictions):
    """Give comparison models exactly the same earlier matches as the full model."""
    predictions = predictions.copy()
    predictions["shared_prediction"] = fit_shared_rate(training["fouls_committed"])["mean"]
    team_means = {}
    for team, games in training.groupby("team"):
        team_means[team] = fit_shared_rate(games["fouls_committed"])["mean"]
    predictions["separate_team_prediction"] = predictions["team"].map(team_means).fillna(10.0)
    return predictions
