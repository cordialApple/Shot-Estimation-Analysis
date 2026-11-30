import numpy as np
import pandas as pd

from shotlab.data import ARTIFACTS, config
from shotlab.features import BLOCKS, PRIMARY_BLOCKS, RIM_X
from shotlab.splits import hash_uniform

PROBE_SIZE = 2000
CLOSEOUT_PROBE_SIZE = 10000
REPEATS = 3
ALE_BINS = 20
ALE_FEATURES = ["closestdefdist", "distance", "shotclock", "closeout_1"]
CLOSEOUT_SUBSETS = {
    "three, catch-and-shoot": {"three": 1, "catch_and_shoot": 1},
    "three, off the dribble": {"three": 1, "catch_and_shoot": 0},
    "two, catch-and-shoot": {"three": 0, "catch_and_shoot": 1},
    "two, off the dribble": {"three": 0, "catch_and_shoot": 0},
}
CLOSEOUT_BAND_FT = (3.0, 6.0)


def probe_mask(shot_ids, size=PROBE_SIZE):
    """The same probe rows on every machine: lowest salted hash among the given shots."""
    order = np.argsort(hash_uniform(shot_ids, "probe"), kind="stable")
    mask = np.zeros(len(shot_ids), dtype=bool)
    mask[order[:size]] = True
    return mask


def permutation_predictions(predict, frame, blocks=PRIMARY_BLOCKS, repeats=REPEATS):
    """Predictions with each feature block shuffled as a unit. frame is indexed by shot_id."""
    ids = frame.index.to_numpy()
    rows = [pd.DataFrame({"shot_id": ids, "block": "none", "repeat": 0, "p": predict(frame)})]
    for block in blocks:
        columns = [c for c in BLOCKS[block] if c in frame]
        for repeat in range(repeats):
            rng = np.random.default_rng([config()["seed"], repeat])
            order = rng.permutation(len(frame))
            shuffled = frame.copy()
            shuffled[columns] = frame[columns].iloc[order].set_axis(frame.index)
            p = predict(shuffled)
            rows.append(pd.DataFrame({"shot_id": ids, "block": block, "repeat": repeat, "p": p}))
    return pd.concat(rows, ignore_index=True)


def move_radially(frame, distance):
    """Changes shot distance along the line from the rim, so x, y and distance stay consistent."""
    moved = frame.copy()
    scale = np.asarray(distance) / np.maximum(frame["distance"].to_numpy(), 1e-6)
    moved["locationx"] = RIM_X + (frame["locationx"].to_numpy() - RIM_X) * scale
    moved["locationy"] = frame["locationy"].to_numpy() * scale
    moved["distance"] = distance
    return moved


def set_feature(frame, feature, value):
    if feature == "distance":
        return move_radially(frame, value)
    moved = frame.copy()
    moved[feature] = value
    return moved


def accumulated_local_effect(predict, frame, feature, bins=ALE_BINS):
    """First-order ALE on the probability scale, centered on the probe sample."""
    values = frame[feature].to_numpy()
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return pd.DataFrame(columns=["feature", "value", "effect", "n"])
    which = np.searchsorted(edges, values, side="right") - 1
    which = np.clip(which, 0, len(edges) - 2)
    upper = predict(set_feature(frame, feature, edges[which + 1]))
    lower = predict(set_feature(frame, feature, edges[which]))
    local = pd.Series(upper - lower).groupby(which).mean()
    local = local.reindex(range(len(edges) - 1)).fillna(0.0)
    counts = np.bincount(which, minlength=len(edges) - 1)
    effect = np.concatenate([[0.0], local.cumsum().to_numpy()])
    midpoint_effect = (effect[:-1] + effect[1:]) / 2
    effect -= (midpoint_effect * counts).sum() / counts.sum()
    return pd.DataFrame(
        {"feature": feature, "value": edges, "effect": effect, "n": np.concatenate([counts, [0]])}
    )


def ale_curves(predict, frame, features=ALE_FEATURES):
    curves = []
    for feature in features:
        if feature == "distance":
            for label, three in [("distance (twos)", 0), ("distance (threes)", 1)]:
                subset = frame[frame["three"] == three]
                curve = accumulated_local_effect(predict, subset, feature)
                curves.append(curve.assign(feature=label))
        else:
            curves.append(accumulated_local_effect(predict, frame, feature))
    return pd.concat(curves, ignore_index=True)


def closeout_curves(predict, frame, bins=8):
    """ALE of closeout distance for shots with the defender in a fixed final-distance band."""
    low, high = CLOSEOUT_BAND_FT
    band = frame[frame["closestdefdist"].between(low, high)]
    curves = []
    for label, conditions in CLOSEOUT_SUBSETS.items():
        subset = band
        for column, value in conditions.items():
            subset = subset[subset[column] == value]
        if len(subset) >= 200:
            curve = accumulated_local_effect(predict, subset, "closeout_1", bins)
            curves.append(curve.assign(subset=label, rows=len(subset)))
    return pd.concat(curves, ignore_index=True)


def explain(predict, frame, blocks=PRIMARY_BLOCKS):
    """frame is the closeout probe indexed by shot_id. The small probe is its lowest-hash subset."""
    probe = frame[probe_mask(frame.index.to_numpy())]
    return {
        "permutation": permutation_predictions(predict, probe, blocks),
        "ale": ale_curves(predict, probe),
        "closeout": closeout_curves(predict, frame),
    }


def explain_pipeline(pipeline, X, shot_ids):
    """Explains a fitted scikit-learn pipeline in the encoded feature space every model shares."""
    encoded = pipeline[0].transform(X).set_axis(np.asarray(shot_ids))
    return explain(lambda frame: pipeline[1:].predict_proba(frame)[:, 1], encoded)


def explain_trained(model, direction):
    """Writes perturbed-probe predictions of a fitted primary model. Outcomes are not read."""
    from shotlab import features, runs, splits

    folder = ARTIFACTS / "explain" / model
    if (folder / f"{direction}__closeout.parquet").exists():
        return
    held_out = features.season_frame(features.load_features(), runs.DIRECTIONS[direction][1])
    manifest = splits.load_manifest()
    panel_ids = manifest.loc[manifest["panel"], "shot_id"]
    panel = held_out[held_out["shot_id"].isin(panel_ids)].reset_index(drop=True)
    in_probe = probe_mask(panel["shot_id"].to_numpy(), CLOSEOUT_PROBE_SIZE)
    probe = panel[in_probe].reset_index(drop=True)
    pipeline = runs.load_model(model, direction)
    tables = explain_pipeline(pipeline, features.model_input(probe), probe["shot_id"])
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(folder / f"{direction}__{name}.parquet", index=False)
