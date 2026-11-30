import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid

from shotlab import explain, metrics, store, tuning
from shotlab.calibration import Platt
from shotlab.data import ARTIFACTS, TARGET, config, load_grid
from shotlab.encoding import RateEncoder
from shotlab.features import CATEGORICAL, KEYS, PRIMARY_BLOCKS, RAW_FEATURES, columns_for
from shotlab.runs import CROSS_SEASON, DIRECTIONS, RATE_BLOCKS, TUNING, ablation_arms
from shotlab.splits import nested_subset

BUNDLE = Path(os.environ.get("SHOTLAB_BUNDLE", ARTIFACTS / "bundle"))
UNITS = ARTIFACTS / "fm_units"
EXPLAIN = ARTIFACTS / "explain"
CHUNK = 2000
ALL_ROWS = 10**9
RAW_ID_COLUMNS = ["shooter_id", "closestdef_id"]
CONTEXT_SEEDS = (0, 1, 2)
FINAL = "S1+S2_to_T"


def load_train(direction, n_train=None, replicate=0):
    seasons, _ = DIRECTIONS[direction]
    parts = [pd.read_parquet(BUNDLE / f"train_{s}.parquet") for s in seasons]
    frame = pd.concat(parts, ignore_index=True)
    if n_train:
        keep = nested_subset(frame["shot_id"].to_numpy(), n_train, replicate)
        frame = frame[keep].reset_index(drop=True)
    return frame


def load_queries(direction):
    return pd.read_parquet(BUNDLE / f"panel_{DIRECTIONS[direction][1]}.parquet")


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_for(*parts):
    text = "|".join(str(p) for p in (config()["seed"],) + parts)
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def model_frame(encoded, source, columns, raw_ids):
    frame = encoded[columns].copy()
    for column in CATEGORICAL:
        if column in frame:
            frame[column] = frame[column].astype(str)
    if raw_ids:
        for column in RAW_ID_COLUMNS:
            frame[column] = source[column].astype(str).to_numpy()
    return frame


def encode(m, pool, queries, columns, raw_ids):
    """Context rows get cross-fitted edges; query rows get edges from the whole pool."""
    encoder = RateEncoder(m=m)
    context = encoder.fit_transform(pool[KEYS + RAW_FEATURES], pool[TARGET].to_numpy())
    asked = encoder.transform(queries[KEYS + RAW_FEATURES])
    context_X = model_frame(context, pool, columns, raw_ids)
    query_X = model_frame(asked, queries, columns, raw_ids)
    return context_X, query_X


def sample_context(strata, rows, sampling, seed):
    """Row positions for the context. 'stratified' allocates by the square root of stratum size."""
    total = len(strata)
    if rows >= total:
        return np.arange(total)
    rng = np.random.default_rng(seed)
    if sampling == "uniform":
        return np.sort(rng.choice(total, rows, replace=False))
    codes, _ = pd.factorize(np.asarray(strata), sort=True)
    sizes = np.bincount(codes)
    weight = np.sqrt(sizes)
    quota = np.minimum(sizes, np.floor(rows * weight / weight.sum()).astype(int))
    spare = sizes - quota
    quota += np.floor((rows - quota.sum()) * spare / spare.sum()).astype(int)
    for stratum in np.argsort(-(sizes - quota), kind="stable")[: rows - quota.sum()]:
        quota[stratum] += 1
    picked = [
        rng.choice(np.flatnonzero(codes == s), quota[s], replace=False) for s in range(len(sizes))
    ]
    return np.sort(np.concatenate(picked))


def build_classifier(model, n_estimators, seed, options):
    if model == "tabfm":
        from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch

        network = tabfm_v1_0_0_pytorch.load(device=device())
        return TabFMClassifier(
            model=network,
            n_estimators=n_estimators,
            random_state=seed,
            batch_size=options.get("batch_size", 1),
            cache_context=options.get("cache_context", True),
            keep_cache_on_device=options.get("keep_cache_on_device", True),
            binary_calibration_method="platt" if options.get("builtin_platt") else None,
        )
    from tabicl import TabICLClassifier

    return TabICLClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        device=device(),
        batch_size=options.get("batch_size", 8),
        kv_cache=options.get("kv_cache", False),
        checkpoint_version=load_grid("tabicl")["checkpoint_version"],
    )


def predict_unit(
    model, unit_id, context_X, context_y, query_X, query_ids, n_estimators, seed, options
):
    """Fit on the context once, predict queries in fixed chunks, resume from finished chunks."""
    unit = UNITS / model / unit_id
    done = unit / "done.parquet"
    if done.exists():
        return pd.read_parquet(done), json.loads((unit / "meta.json").read_text())
    unit.mkdir(parents=True, exist_ok=True)
    started = time.time()
    classifier = None
    parts = []
    for start in range(0, len(query_X), CHUNK):
        path = unit / f"chunk_{start // CHUNK:05d}.parquet"
        if not path.exists():
            if classifier is None:
                unfitted = build_classifier(model, n_estimators, seed, options)
                classifier = unfitted.fit(context_X, np.asarray(context_y))
                positive = list(classifier.classes_).index(1)
            block = query_X.iloc[start : start + CHUNK]
            ids = query_ids[start : start + CHUNK]
            p = classifier.predict_proba(block)[:, positive].astype(float)
            chunk = pd.DataFrame({"shot_id": ids, "p_raw": p})
            partial = path.with_suffix(".partial")
            chunk.to_parquet(partial, index=False)
            partial.replace(path)
        parts.append(pd.read_parquet(path))
    out = pd.concat(parts, ignore_index=True)
    assert len(out) == len(query_X)
    assert out["shot_id"].is_unique
    assert np.isfinite(out["p_raw"]).all()
    meta = {
        "seconds": time.time() - started,
        "context_rows": len(context_X),
        "queries": len(query_X),
        "n_estimators": n_estimators,
        "seed": seed,
        "device": device(),
        "options": options,
    }
    (unit / "meta.json").write_text(json.dumps(meta))
    out.to_parquet(done, index=False)
    return out, meta


def resolve(point, max_context):
    rows = point["context_rows"]
    resolved = dict(point)
    resolved["context_rows"] = (max_context or ALL_ROWS) if rows == "max" else int(rows)
    return resolved


def grid_points(grid_spec, max_context):
    seen, points = set(), []
    for point in ParameterGrid(grid_spec["param_grid"]):
        resolved = resolve(point, max_context)
        key = json.dumps(resolved, sort_keys=True)
        if key not in seen:
            seen.add(key)
            points.append(resolved)
    return points


def run_config(model, direction, arm, blocks, grid_spec, n_train, replicate, raw_ids, options):
    return {
        "model": model,
        "arm": arm,
        "direction": direction,
        "blocks": list(blocks),
        "grid": grid_spec,
        "n_train": n_train,
        "replicate": replicate,
        "raw_ids": raw_ids,
        "options": options,
    }


def selection_path(cfg):
    return TUNING / cfg["model"] / f"{store.stem(cfg, 'selection')}.json"


def tuning_queries(train, block):
    inside = (train["month_block"] == block).to_numpy()
    if inside.sum() > config()["tuning_query_size"]:
        inside = inside & train["tuning_query"].to_numpy()
    return inside


def tune(cfg, train, columns, progress=print):
    """Month-blocked tuning on training-season rows only. Returns fold scores and predictions."""
    model, options, raw_ids = cfg["model"], cfg["options"], cfg["raw_ids"]
    points = grid_points(cfg["grid"], options.get("max_context"))
    blocks = train["month_block"].to_numpy()
    records, predictions = [], {}
    for block in np.unique(blocks):
        pool = train[blocks != block].reset_index(drop=True)
        queries = train[tuning_queries(train, block)].reset_index(drop=True)
        truth = queries[TARGET].to_numpy().astype(int)
        for m in sorted({p["m"] for p in points}):
            context_X, query_X = encode(m, pool, queries, columns, raw_ids)
            for index, point in enumerate(points):
                if point["m"] != m:
                    continue
                strata = pool["shot_family"].astype(str)
                sample_seed = seed_for(
                    cfg["direction"], "tune", block, point["context_rows"], point["sampling"]
                )
                rows = sample_context(strata, point["context_rows"], point["sampling"], sample_seed)
                unit_id = f"{store.stem(cfg, 'tune')}__{store.config_hash(point)}__fold{block}"
                out, meta = predict_unit(
                    model,
                    unit_id,
                    context_X.iloc[rows],
                    pool[TARGET].to_numpy()[rows],
                    query_X,
                    queries["shot_id"].to_numpy(),
                    point["n_estimators"],
                    seed_for("member", point["n_estimators"]),
                    options,
                )
                p = out["p_raw"].to_numpy()
                records.append(
                    {
                        "point": index,
                        "fold": int(block),
                        "log_loss": float(metrics.per_row_log_loss(truth, p).mean()),
                        "brier": float(metrics.per_row_brier(truth, p).mean()),
                        "auc": float(roc_auc_score(truth, p)),
                        "seconds": meta["seconds"],
                        "context_rows_used": meta["context_rows"],
                    }
                )
                predictions[(index, int(block))] = out.assign(fold=int(block), y=truth)
                progress(
                    f"{model} {cfg['direction']} {cfg['arm']} fold {block} {point} log_loss {records[-1]['log_loss']:.4f} "
                    f"{meta['seconds']:.0f}s"
                )
    return points, pd.DataFrame(records), predictions


def select(points, records, simplicity_order):
    pivot = records.pivot(index="point", columns="fold", values="log_loss").sort_index()
    results = {
        "params": [points[i] for i in pivot.index],
        "mean_test_log_loss": -pivot.mean(axis=1).to_numpy(),
        "std_test_log_loss": pivot.std(axis=1, ddof=0).fillna(0).to_numpy(),
    }
    results.update({f"split{i}_test_log_loss": None for i in range(pivot.shape[1])})
    chosen = tuning.one_standard_error_index(results, simplicity_order)
    best = int(np.argmax(results["mean_test_log_loss"]))
    return int(pivot.index[chosen]), int(pivot.index[best])


def run_fm(
    model,
    direction,
    arm="primary",
    blocks=PRIMARY_BLOCKS,
    grid_spec=None,
    n_train=None,
    replicate=0,
    raw_ids=False,
    options=None,
    context_seeds=(0,),
    progress=print,
):
    """Tune on the training season, then predict the held-out panel once per context seed."""
    spec = load_grid(model)
    grid_spec = grid_spec or {k: spec[k] for k in ("param_grid", "simplicity_order")}
    options = {**spec.get("options", {}), **(options or {})}
    cfg = run_config(model, direction, arm, blocks, grid_spec, n_train, replicate, raw_ids, options)
    columns = [c for c in columns_for(blocks) if not (raw_ids and c.endswith("_edge"))]
    train = load_train(direction, n_train, replicate)
    path = selection_path(cfg)
    if path.exists():
        selection = json.loads(path.read_text())
    else:
        points, records, predictions = tune(cfg, train, columns, progress)
        chosen, best = select(points, records, grid_spec["simplicity_order"])
        folds = sorted(records["fold"].unique())
        oof = pd.concat([predictions[(chosen, fold)] for fold in folds], ignore_index=True)
        platt = Platt().fit(oof["p_raw"].to_numpy(), oof["y"].to_numpy())
        oof["p_cal"] = platt.apply(oof["p_raw"].to_numpy())
        store.write(oof[["shot_id", "fold", "p_raw", "p_cal"]], cfg, "inner_oof")
        summary = records.groupby("point")[["log_loss", "brier", "auc", "seconds"]].mean()
        selection = {
            "run_config": cfg,
            "config_hash": store.config_hash(cfg),
            "best_params": points[chosen],
            "best_by_mean_params": points[best],
            "cv_log_loss_selected": float(summary.loc[chosen, "log_loss"]),
            "cv_log_loss_best": float(summary.loc[best, "log_loss"]),
            "cv_auc_selected": float(summary.loc[chosen, "auc"]),
            "configurations": len(points),
            "train_rows": int(len(train)),
            "base_rate": float(train[TARGET].mean()),
            "platt": platt.params(),
            "tuning_seconds": float(records["seconds"].sum()),
        }
        TUNING.joinpath(model).mkdir(parents=True, exist_ok=True)
        table = records.join(pd.DataFrame(points).add_prefix("param_"), on="point")
        table["selected"] = table["point"] == chosen
        table.to_parquet(path.with_suffix(".parquet"), index=False)
        path.write_text(json.dumps(selection, indent=2, default=str))
    if store.exists(cfg, "eval"):
        return selection
    chosen = selection["best_params"]
    platt = Platt()
    platt.slope_ = selection["platt"]["slope"]
    platt.intercept_ = selection["platt"]["intercept"]
    queries = load_queries(direction).head(options.get("query_limit") or ALL_ROWS)
    context_X, query_X = encode(chosen["m"], train, queries, columns, raw_ids)
    frames, seconds = [], 0.0
    for context_seed in context_seeds:
        rows = sample_context(
            train["shot_family"].astype(str),
            chosen["context_rows"],
            chosen["sampling"],
            seed_for(direction, "eval", context_seed, chosen["context_rows"], chosen["sampling"]),
        )
        unit_id = f"{store.stem(cfg, 'eval')}__seed{context_seed}"
        out, meta = predict_unit(
            model,
            unit_id,
            context_X.iloc[rows],
            train[TARGET].to_numpy()[rows],
            query_X,
            queries["shot_id"].to_numpy(),
            chosen["n_estimators"],
            seed_for("member", chosen["n_estimators"], context_seed),
            options,
        )
        seconds += meta["seconds"]
        p_cal = platt.apply(out["p_raw"].to_numpy())
        frames.append(out.assign(context_seed=context_seed, p_cal=p_cal))
        progress(f"{model} {direction} {arm} eval seed {context_seed} {meta['seconds']:.0f}s")
    store.write(pd.concat(frames, ignore_index=True), cfg, "eval", extra={"seconds": seconds})
    return selection


def pilot(model, direction, context_sizes, n_estimators=8, queries=2000, options=None):
    """Timing and memory on training-season rows only: block 0 queries, other blocks as context."""
    import torch

    spec = load_grid(model)
    options = {**spec.get("options", {}), **(options or {})}
    train = load_train(direction)
    blocks = train["month_block"].to_numpy()
    pool = train[blocks != 0].reset_index(drop=True)
    asked = train[blocks == 0].head(queries).reset_index(drop=True)
    context_X, query_X = encode(300, pool, asked, columns_for(PRIMARY_BLOCKS), False)
    truth = asked[TARGET].to_numpy().astype(int)
    rows = []
    for size in context_sizes:
        size = min(size, len(pool))
        picked = sample_context(
            pool["shot_family"].astype(str), size, "uniform", seed_for("pilot", size)
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            started = time.time()
            classifier = build_classifier(model, n_estimators, 0, options).fit(
                context_X.iloc[picked], pool[TARGET].to_numpy()[picked]
            )
            fitted = time.time()
            p = classifier.predict_proba(query_X)[:, list(classifier.classes_).index(1)]
            ended = time.time()
            row = {
                "context": size,
                "fit_s": fitted - started,
                "predict_s": ended - fitted,
                "ms_per_row": 1000 * (ended - fitted) / len(query_X),
                "log_loss": float(metrics.per_row_log_loss(truth, p).mean()),
                "status": "ok",
            }
            del classifier
        except RuntimeError as error:
            row = {"context": size, "status": f"failed: {str(error)[:80]}"}
        if torch.cuda.is_available():
            row["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
        rows.append(row)
        print(row)
    return pd.DataFrame(rows)


def primary_config(model, direction):
    spec = load_grid(model)
    grid_spec = {k: spec[k] for k in ("param_grid", "simplicity_order")}
    return run_config(
        model,
        direction,
        "primary",
        PRIMARY_BLOCKS,
        grid_spec,
        None,
        0,
        False,
        spec.get("options", {}),
    )


def load_selection(model, direction):
    return json.loads(selection_path(primary_config(model, direction)).read_text())


def fixed_grid(model, direction, overrides=None, vary_m=True):
    """Settings fixed at the primary selection of the same direction; vary_m re-tunes m."""
    spec = load_grid(model)
    chosen = load_selection(model, direction)["best_params"]
    grid = {name: [value] for name, value in chosen.items()}
    grid.update(overrides or {})
    if vary_m:
        grid["m"] = spec["param_grid"]["m"]
    return {"param_grid": grid, "simplicity_order": spec["simplicity_order"]}


def final_grid(model):
    """Test-season candidates: the configurations selected in the two cross-season directions."""
    grids = []
    for direction in CROSS_SEASON:
        chosen = load_selection(model, direction)["best_params"]
        grids.append({name: [value] for name, value in chosen.items()})
    return {"param_grid": grids, "simplicity_order": load_grid(model)["simplicity_order"]}


def explain_fm(model, direction, progress=print):
    """Perturbed-probe predictions at the selected primary configuration. Outcomes are not read."""
    folder = EXPLAIN / model
    if (folder / f"{direction}__closeout.parquet").exists():
        return
    cfg = primary_config(model, direction)
    chosen = load_selection(model, direction)["best_params"]
    train = load_train(direction)
    queries = load_queries(direction)
    in_probe = explain.probe_mask(queries["shot_id"].to_numpy(), explain.CLOSEOUT_PROBE_SIZE)
    queries = queries[in_probe].reset_index(drop=True)
    context_X, query_X = encode(chosen["m"], train, queries, columns_for(PRIMARY_BLOCKS), False)
    rows = sample_context(
        train["shot_family"].astype(str),
        chosen["context_rows"],
        chosen["sampling"],
        seed_for(direction, "eval", 0, chosen["context_rows"], chosen["sampling"]),
    )
    member_seed = seed_for("member", chosen["n_estimators"], 0)
    classifier = build_classifier(model, chosen["n_estimators"], member_seed, cfg["options"])
    classifier.fit(context_X.iloc[rows], train[TARGET].to_numpy()[rows])
    positive = list(classifier.classes_).index(1)

    def predict(frame):
        parts = [
            classifier.predict_proba(frame.iloc[start : start + CHUNK])[:, positive]
            for start in range(0, len(frame), CHUNK)
        ]
        progress(f"{model} {direction} explain {len(frame)} rows")
        return np.concatenate(parts).astype(float)

    tables = explain.explain(predict, query_X.set_axis(queries["shot_id"].to_numpy()))
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(folder / f"{direction}__{name}.parquet", index=False)


def run_suite(suite, model, directions=CROSS_SEASON, progress=print):
    if suite == "final":
        return run_fm(model, FINAL, grid_spec=final_grid(model), progress=progress)
    for direction in directions:
        if suite == "primary":
            run_fm(model, direction, context_seeds=CONTEXT_SEEDS, progress=progress)
        elif suite == "as_shipped":
            run_fm(
                model,
                direction,
                arm="as_shipped",
                grid_spec=fixed_grid(model, direction, vary_m=False),
                options={"builtin_platt": True},
                progress=progress,
            )
        elif suite == "raw_ids":
            run_fm(
                model,
                direction,
                arm="raw_ids",
                grid_spec=fixed_grid(model, direction, vary_m=False),
                raw_ids=True,
                progress=progress,
            )
        elif suite == "ablation":
            for arm, blocks in ablation_arms().items():
                grid_spec = fixed_grid(model, direction, vary_m=bool(RATE_BLOCKS & set(blocks)))
                run_fm(
                    model,
                    direction,
                    arm=f"ablation:{arm}",
                    blocks=blocks,
                    grid_spec=grid_spec,
                    progress=progress,
                )
        elif suite == "learning_curve":
            curve = config()["learning_curve"]
            grid_spec = fixed_grid(
                model, direction, {"context_rows": ["max"], "sampling": ["uniform"]}
            )
            for size in curve["sizes"]:
                for replicate in range(curve["replicates"][size]):
                    run_fm(
                        model,
                        direction,
                        arm="learning_curve",
                        grid_spec=grid_spec,
                        n_train=size,
                        replicate=replicate,
                        progress=progress,
                    )
        elif suite == "explain":
            explain_fm(model, direction, progress)
        else:
            raise ValueError(suite)
