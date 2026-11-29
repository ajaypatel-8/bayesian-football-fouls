"""Define and fit the foul model. Run this file for the historical training fit.

Expected fouls depend on season, team, opponent, referee, and venue.
Team and referee effects stay constant across seasons.
"""

from pathlib import Path
from tempfile import NamedTemporaryFile

import arviz_stats as azs
import numpy as np
import pandas as pd
import pymc as pm

from foul_data import HOLDOUT_SEASON, PROJECT_DIR, TRAINING_SEASONS, load_team_data

RANDOM_SEED = 42
DRAWS = 1000
TUNE = 1000
CHAINS = 4
TARGET_ACCEPT = 0.9
HYPERPARAMETERS = [
    "log_baseline", "home_effect", "season_sd",
    "committing_sd", "drawing_sd", "refereeing_sd",
]
EFFECT_NAMES = [
    "season_effect", "committing_effect", "drawing_effect", "refereeing_effect",
]


def pooled_effect(name, dimension, prior_sd):
    """Create one group of effects, with a shared spread learned from the data."""
    spread = pm.HalfNormal(f"{name}_sd", sigma=prior_sd)
    raw = pm.Normal(f"{name}_raw", mu=0, sigma=1, dims=dimension)
    # Center at zero so these adjustments do not duplicate the baseline.
    centered = raw - raw.mean()
    return pm.Deterministic(f"{name}_effect", centered * spread, dims=dimension)


def build_fouls_model(training):
    teams = pd.Index(sorted(set(training["team"]) | set(training["opponent"])))
    referees = pd.Index(sorted(training["referee"].unique()))
    seasons = pd.Index(sorted(training["season"].unique()))
    coords = {
        "team": teams.tolist(),
        "referee": referees.tolist(),
        "season": seasons.tolist(),
        "observation": range(len(training)),
    }

    # Each row needs the positions of its team, opponent, referee, and season.
    team_index = teams.get_indexer(training["team"])
    opponent_index = teams.get_indexer(training["opponent"])
    referee_index = referees.get_indexer(training["referee"])
    season_index = seasons.get_indexer(training["season"])
    venue = training["is_home"].to_numpy(dtype=float) - 0.5  # home +0.5; away -0.5

    with pm.Model(coords=coords) as model:
        log_baseline = pm.Normal("log_baseline", mu=np.log(10), sigma=0.3)
        home_effect = pm.Normal("home_effect", mu=0, sigma=0.15)

        season = pooled_effect("season", "season", prior_sd=0.15)
        committing = pooled_effect("committing", "team", prior_sd=0.3)
        drawing = pooled_effect("drawing", "team", prior_sd=0.3)
        refereeing = pooled_effect("refereeing", "referee", prior_sd=0.15)

        log_expected_fouls = (
            log_baseline
            + season[season_index]
            + committing[team_index]
            + drawing[opponent_index]
            + refereeing[referee_index]
            + home_effect * venue
        )
        pm.Poisson(
            "fouls",
            mu=pm.math.exp(log_expected_fouls),
            observed=training["fouls_committed"].to_numpy(),
            dims="observation",
        )
    return model


def sample_prior(model):
    with model:
        return pm.sample_prior_predictive(draws=500, random_seed=RANDOM_SEED)


def fit_model(model):
    with model:
        return pm.sample(
            draws=DRAWS, tune=TUNE, chains=CHAINS,
            target_accept=TARGET_ACCEPT, random_seed=RANDOM_SEED,
        )


def summarize_fit(samples):
    """Check every effect, not just the common parameters."""
    summary = azs.summary(
        samples, var_names=HYPERPARAMETERS + EFFECT_NAMES, ci_prob=0.95, round_to=4,
    )
    checks = {
        "divergences": int(samples["sample_stats"]["diverging"].sum().item()),
        "max_r_hat": float(summary["r_hat"].max()),
        "min_bulk_ess": float(summary["ess_bulk"].min()),
        "min_tail_ess": float(summary["ess_tail"].min()),
    }
    diagnostic_values = summary[["r_hat", "ess_bulk", "ess_tail"]].to_numpy(dtype=float)
    checks["sampling_ok"] = bool(
        np.isfinite(diagnostic_values).all()
        and checks["divergences"] == 0
        and checks["max_r_hat"] <= 1.01
        and checks["min_bulk_ess"] >= 400
        and checks["min_tail_ess"] >= 400
    )
    return summary, checks


def save_posterior(samples, destination: Path):
    """Write separately, then replace: avoids overwriting a locked notebook file."""
    with NamedTemporaryFile(dir=destination.parent, suffix=".nc", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        samples.to_netcdf(temporary_path, engine="h5netcdf")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    training = load_team_data(TRAINING_SEASONS)
    model = build_fouls_model(training)
    print(f"Training observations: {len(training):,}; holdout season: {HOLDOUT_SEASON}")

    prior = sample_prior(model)
    prior_quantiles = prior["prior_predictive"]["fouls"].quantile(
        [0.025, 0.5, 0.975], dim=["chain", "draw", "observation"],
    )
    print("Prior predictive count quantiles:", prior_quantiles.values)

    samples = fit_model(model)
    summary, checks = summarize_fit(samples)
    samples.attrs["training_seasons"] = ",".join(TRAINING_SEASONS)
    samples.attrs["model_description"] = "Poisson: season + team + opponent + referee + venue"

    output_dir = PROJECT_DIR / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_posterior(samples, output_dir / "fouls_model_posterior.nc")
    summary.to_csv(output_dir / "fouls_model_summary.csv")
    training.to_csv(output_dir / "fouls_model_training.csv", index=False)
    print(summary.loc[HYPERPARAMETERS].to_string())
    print(pd.Series(checks).to_string())
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
