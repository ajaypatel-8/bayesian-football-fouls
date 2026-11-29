"""Turn posterior draws into predictions. This file does not fit a model."""

import numpy as np
import pandas as pd


def posterior_array(posterior, name, dimension=None):
    """Combine chains and draws into one sample axis."""
    samples = posterior[name].stack(sample=("chain", "draw"))
    if dimension is None:
        return samples.transpose("sample").values
    return samples.transpose("sample", dimension).values


def effect_draws(posterior, group, dimension, labels, rng):
    """Return one column of effect draws for each fixture's label.

    Known labels use their fitted effects. An unseen label gets a sampled effect
    from the learned group distribution, reused wherever that label appears.
    """
    known_labels = pd.Index(posterior.coords[dimension].values)
    fitted_effects = posterior_array(posterior, f"{group}_effect", dimension)
    spread = posterior_array(posterior, f"{group}_sd")
    raw_mean = posterior_array(posterior, f"{group}_raw", dimension).mean(axis=1)
    effects_by_label = {}

    for label in pd.unique(labels):
        position = known_labels.get_indexer([label])[0]
        if position >= 0:
            effects_by_label[label] = fitted_effects[:, position]
        else:
            new_raw = rng.normal(size=len(spread))
            # Use the training group's reference point for a new label too.
            effects_by_label[label] = (new_raw - raw_mean) * spread

    return np.column_stack([effects_by_label[label] for label in labels])


def predict_fixtures(posterior, fixtures, seed=42):
    rng = np.random.default_rng(seed)
    baseline = posterior_array(posterior, "log_baseline")
    home_effect = posterior_array(posterior, "home_effect")
    committing = effect_draws(posterior, "committing", "team", fixtures["team"], rng)
    drawing = effect_draws(posterior, "drawing", "team", fixtures["opponent"], rng)
    refereeing = effect_draws(posterior, "refereeing", "referee", fixtures["referee"], rng)
    season = effect_draws(posterior, "season", "season", fixtures["season"], rng)

    predictions = []
    for position, (_, fixture) in enumerate(fixtures.iterrows()):
        venue = 0.5 if fixture["is_home"] else -0.5
        log_rate = (
            baseline + season[:, position]
            + committing[:, position] + drawing[:, position]
            + refereeing[:, position] + home_effect * venue
        )
        # Each draw supplies a rate, then a possible whole-number match count.
        rates = np.exp(log_rate)
        counts = rng.poisson(rates)
        lower, upper = np.quantile(counts, [0.025, 0.975], method="inverted_cdf")
        predictions.append({
            "prediction": rates.mean(),
            "predictive_lower": lower,
            "predictive_upper": upper,
            "unseen_team": fixture["team"] not in posterior.coords["team"].values,
            "unseen_opponent": fixture["opponent"] not in posterior.coords["team"].values,
            "unseen_referee": fixture["referee"] not in posterior.coords["referee"].values,
            "unseen_season": fixture["season"] not in posterior.coords["season"].values,
        })
    return pd.DataFrame(predictions, index=fixtures.index)
