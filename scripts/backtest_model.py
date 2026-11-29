"""Predict 2026/27 one match date at a time, always training on earlier dates.

Referee appointments are assumed known before the match. We reconstruct history
from today's CSVs; we do not have snapshots of later provider corrections.
"""

import argparse

import pandas as pd

import fit_model as fitting
from baselines import add_baseline_predictions
from foul_data import ALL_SEASONS, HOLDOUT_SEASON, PROJECT_DIR, load_team_data
from predict_fouls import predict_fixtures


def split_at_date(data, forecast_date):
    """Never train on either side of a same-day or future match."""
    date = pd.Timestamp(forecast_date)
    training = data.loc[data["date"] < date].copy().reset_index(drop=True)
    fixtures = data.loc[
        data["season"].eq(HOLDOUT_SEASON) & data["date"].eq(date)
    ].copy().reset_index(drop=True)
    if training.empty or fixtures.empty:
        raise ValueError(f"No training observations or fixtures at {date.date()}")
    return training, fixtures


def make_plan(data, start_date=None, end_date=None, max_dates=None):
    current_season = data.loc[data["season"].eq(HOLDOUT_SEASON)]
    dates = sorted(current_season["date"].unique())
    if start_date:
        dates = [date for date in dates if date >= pd.Timestamp(start_date)]
    if end_date:
        dates = [date for date in dates if date <= pd.Timestamp(end_date)]
    if max_dates is not None:
        dates = dates[:max_dates]
    if not dates:
        raise ValueError("No match dates match the requested range.")

    rows = []
    for date in dates:
        training, fixtures = split_at_date(data, date)
        rows.append({
            "forecast_date": pd.Timestamp(date),
            "training_through": training["date"].max(),
            "training_observations": len(training),
            "fixtures": fixtures["match_id"].nunique(),
        })
    return pd.DataFrame(rows)


def run_date(data, forecast_date, output_dir, resume=False):
    training, fixtures = split_at_date(data, forecast_date)
    date_label = pd.Timestamp(forecast_date).strftime("%Y-%m-%d")
    directory = output_dir / date_label
    directory.mkdir(parents=True, exist_ok=True)
    predictions_path = directory / "predictions.csv"
    complete = directory / "complete.txt"

    # Resume only when explicitly requested, with unchanged code and data.
    if resume and complete.exists() and predictions_path.exists():
        print(f"{date_label}: reusing saved result", flush=True)
        return pd.read_csv(
            predictions_path, dtype={"season": str},
            parse_dates=["date", "forecast_date", "training_through"],
        )

    # Interrupted runs must not count as complete.
    complete.unlink(missing_ok=True)
    print(f"{date_label}: training on {len(training):,} rows", flush=True)
    model = fitting.build_fouls_model(training)
    samples = fitting.fit_model(model)
    diagnostics, checks = fitting.summarize_fit(samples)
    if not checks["sampling_ok"]:
        print(f"WARNING: inspect sampling diagnostics for {date_label}")

    # Prediction sees fixture details, not actual foul counts.
    features = fixtures[["season", "team", "opponent", "referee", "is_home"]]
    forecast = predict_fixtures(samples["posterior"], features, seed=fitting.RANDOM_SEED)
    predictions = pd.concat([fixtures, forecast], axis=1)
    predictions = add_baseline_predictions(training, predictions)
    predictions["forecast_date"] = pd.Timestamp(forecast_date)
    predictions["training_through"] = training["date"].max()
    predictions["training_observations"] = len(training)
    predictions["sampling_ok"] = checks["sampling_ok"]
    predictions["covered_95"] = predictions["fouls_committed"].between(
        predictions["predictive_lower"], predictions["predictive_upper"],
    )

    samples.attrs["forecast_date"] = date_label
    samples.attrs["training_through"] = str(training["date"].max().date())
    fitting.save_posterior(samples, directory / "posterior.nc")
    diagnostics.to_csv(directory / "diagnostics.csv")
    pd.Series(checks).to_csv(directory / "sampling_checks.csv")
    predictions.to_csv(predictions_path, index=False)
    complete.write_text("Saved successfully.\n")  # Write only after all files are saved.
    return predictions


def score_predictions(predictions):
    rows = []
    for column in ["shared_prediction", "separate_team_prediction", "prediction"]:
        errors = predictions["fouls_committed"] - predictions[column]
        rows.append({
            "model": column,
            "observations": len(predictions),
            "MAE": errors.abs().mean(),
            "MSE": errors.pow(2).mean(),
        })
    return pd.DataFrame(rows).set_index("model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true", help="List dates without fitting.")
    parser.add_argument("--start-date", help="First forecast date (YYYY-MM-DD).")
    parser.add_argument("--end-date", help="Last forecast date (YYYY-MM-DD).")
    parser.add_argument("--max-dates", type=int, help="Limit the number of forecast dates.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed dates; only use with unchanged code and data.")
    args = parser.parse_args()
    if args.max_dates is not None and args.max_dates < 1:
        parser.error("--max-dates must be positive")

    data = load_team_data(ALL_SEASONS)
    plan = make_plan(data, args.start_date, args.end_date, args.max_dates)
    print(plan.to_string(index=False))
    print(f"{len(plan)} date-level fits; {plan['fixtures'].sum()} fixtures.", flush=True)
    if args.plan_only:
        return

    output_dir = PROJECT_DIR / "outputs" / f"backtest_{HOLDOUT_SEASON}"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for date in plan["forecast_date"]:
        predictions = run_date(data, date, output_dir, resume=args.resume)
        results.append(predictions)

    predictions = pd.concat(results, ignore_index=True)
    metrics = score_predictions(predictions)
    plan.to_csv(output_dir / "latest_run_plan.csv", index=False)
    predictions.to_csv(output_dir / "latest_run_predictions.csv", index=False)
    metrics.to_csv(output_dir / "latest_run_metrics.csv")
    print("Metrics for dates selected in THIS run:")
    print(metrics.to_string())
    print("95% interval coverage:", predictions["covered_95"].mean())
    flagged = predictions.loc[~predictions["sampling_ok"], "forecast_date"].nunique()
    print("Dates with flagged sampling:", flagged)
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
