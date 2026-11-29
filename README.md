# Bayesian Football Fouls

A simple-ish project to predict Premier League team foul counts, adjusting for the team, opponent, referee, home/away, and season through a Bayesian framework. This uses data from data from
[football-data.co.uk](https://www.football-data.co.uk/englandm.php), covering
2021/22–2026/27. The set-up backtest predicts each 2026/27 match date using only earlier matches.

In the future, I may see if any of this Actually Matters in terms of results, but this project was more about getting exposure with Bayesian modeling than anything.

## Reading order

Notes for myself, but also if you're interested on how to read through this:

1. [foul_data.py](scripts/foul_data.py) — load, clean, and reshape match data.
2. [fit_model.py](scripts/fit_model.py) — define and fit the hierarchical model.
3. [predict_fouls.py](scripts/predict_fouls.py) — turn posterior draws into predictions.
4. [backtest_model.py](scripts/backtest_model.py) — evaluate predictions through the season.

Use [explore_fouls.ipynb](notebooks/explore_fouls.ipynb) for data exploration and
baselines, and [evaluate_model.ipynb](notebooks/evaluate_model.ipynb) for saved-model
analysis.

Backtests refit by default. Use `--resume` to reuse completed dates only when the
code and data have not changed.
