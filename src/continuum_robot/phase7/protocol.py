"""Data lineage, immutable stage manifests and validation-only geometry selection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_robot.common.integrity import POLICY, digest, verify
from continuum_robot.common.paths import ROOT, FINAL_RESULTS
from continuum_robot.kinematics import pcc_model as pcc
from continuum_robot.phase5 import review_v2 as v2
from continuum_robot.phase5.pipeline import INPUTS, XYZ

OUT = FINAL_RESULTS / "phase7"
ART = ROOT / "artifacts" / "phase7"
FREEZE = ART / "geometry"
SPLIT = v2.DEFAULT_SPLITS / "random.json"
SEED = 42
N = 500
SIZES = (21174, 4538, 4538)
SAMPLE = "numpy.default_rng(42).choice(test_ids, size=500, replace=False); saved test order"
UNITS = "XYZ assumed millimetres; empirical frame, no independent calibration"
BASE = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sources(*paths):
    return {path: digest(BASE / path) for path in paths}


def sealed(directory, context):
    """Reuse only complete matching stages. A partial write is never a cache hit."""
    if not directory.exists():
        return False
    manifest = load(directory / "manifest.json")
    require(manifest["context"] == context and manifest["hash_policy"] == POLICY,
            f"Stale stage: {directory}. Archive it separately before rebuilding.")
    filenames = {f.name for f in directory.iterdir() if f.is_file() and f.name != "manifest.json"}
    require(filenames and filenames == set(manifest["files"]), f"Incomplete stage: {directory}")
    for filename, expected in manifest["files"].items():
        verify(directory / filename, expected, POLICY)
    return True


def seal(directory, context):
    files = {f.name: digest(f) for f in directory.iterdir() if f.is_file() and f.name != "manifest.json"}
    manifest = {"context": context, "hash_policy": POLICY, "files": files}
    with (directory / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)


def checked_inputs(name="random"):
    # The archived v2 provenance is the trust anchor, not a freshly calculated digest.
    archive = v2.DEFAULT_OUTPUT / name / "provenance.json"
    previous = load(archive)
    policy = previous.get("hash_policy")
    require(previous["version"] == v2.VERSION, "Unexpected v2 archive")
    verify(v2.DEFAULT_SPLITS / f"{name}.json", previous["split_sha256"], policy)
    verify(v2.DEFAULT_DATA / "Dataset-Actions-Positions.txt", previous["source_sha256"], policy)
    frame, split, groups, hashes = v2.load_inputs(v2.DEFAULT_DATA, v2.DEFAULT_SPLITS, name)
    require(split["seed"] == SEED and split["test"] == previous["test_ids"], "Wrong test split")
    if name == "random":
        require(tuple(map(len, groups)) == SIZES, "Unexpected random split sizes")
    hashes.update(archive_sha256=digest(archive), hash_policy=POLICY,
                  index_file=str((v2.DEFAULT_SPLITS / f"{name}.json").relative_to(ROOT).as_posix()))
    return frame, groups, hashes


def check_commands(raw):
    require(raw.ndim == 2 and raw.shape[1] == 3 and np.isfinite(raw).all()
            and ((raw >= 0) & (raw <= 100) & (raw == np.rint(raw))).all()
            and (np.count_nonzero(raw, axis=1) <= 2).all()
            and len(np.unique(raw, axis=0)) == len(raw), "Invalid or duplicate recorded commands")


def flagged_table(rows):
    flags = rows.is_outlier.to_numpy()
    require(flags.dtype == bool, "Invalid QA flags")
    result = []
    for group, mask in (("all", np.ones(len(rows), bool)), ("flagged", flags), ("unflagged", ~flags)):
        for method in v2.METHODS:
            errors = rows.loc[mask, f"e_{method}"].to_numpy(float)
            result.append(dict(group=group, method=method, N=len(errors),
                               RMSE_mm=float(np.sqrt(np.mean(errors**2))) if len(errors) else None))
    return pd.DataFrame(result)


def quality():
    frame, groups, hashes = checked_inputs()
    raw = frame[INPUTS].to_numpy(float)
    check_commands(raw)
    possible = {(i, j, k) for i in range(101) for j in range(101)
                for k in (range(101) if not i or not j else (0,))}
    missing = possible - set(map(tuple, raw.astype(int)))
    require(missing == {(k, 2*k, 0) for k in range(51)}, "Unexpected missing configurations")
    prior = v2.DEFAULT_OUTPUT / "random"
    info = load(prior / "provenance.json")
    verify(prior / "predictions.csv", info["predictions_sha256"], info.get("hash_policy"))
    rows = pd.read_csv(prior / "predictions.csv")
    require(rows.row_id.tolist() == groups[2].tolist() and
            np.array_equal(rows.is_outlier, frame.loc[groups[2], "is_outlier"]), "Historical QA mismatch")
    folder = OUT / "quality"
    if not sealed(folder, hashes):
        folder.mkdir(parents=True)
        pd.DataFrame(sorted(missing), columns=INPUTS).to_csv(folder / "missing_raw.csv", index=False)
        flagged_table(rows).to_csv(folder / "historical_random_qa.csv", index=False)
        v2.save_json(folder / "summary.json", dict(**hashes, rows=len(raw), missing=len(missing),
                     units=UNITS, split_sizes=SIZES, historical_geometry=pcc.LEGACY))
        seal(folder, hashes)
    print("Quality: 30250 valid; missing origin + 50 (k,2k,0); split", SIZES)


def validation_context(hashes):
    require(sealed(OUT / "quality", hashes), "Run quality first")
    return dict(inputs=hashes, code=sources("kinematics/pcc_model.py", "phase5/review_v2.py",
                "phase5/pipeline.py", "common/integrity.py", "common/synthetic_validation_common.py",
                "phase3/train_nn.py", "phase7/protocol.py"), L=pcc.L, d=pcc.d, variants=pcc.VARIANTS)


def compare():
    frame, (train, val, _), hashes = checked_inputs()
    context = validation_context(hashes)
    folder = OUT / "validation"
    if not sealed(folder, context):
        data = frame.loc[np.concatenate([train, val])]
        commands = data[INPUTS].to_numpy(float)
        xyz = data[XYZ].to_numpy(float)
        rows, choices = [], {}
        probe = np.array([10., 10., 0.])
        legacy = np.asarray(pcc.pcc_forward(*probe)[:3])
        for variant, assumption in pcc.VARIANTS.items():
            _, best, _ = v2.choose_registration(
                commands, xyz, np.arange(len(train)), np.arange(len(train), len(data)),
                pcc_forward=lambda u: pcc.endpoints(u, variant))
            change = float(np.linalg.norm(pcc.endpoints(probe, variant) - legacy))
            require(change > 1e-8, "Unexpected endpoint parity: review compatibility before proceeding")
            choices[variant] = best
            rows.append(dict(geometry=variant, assumption=assumption, registration=best["method"],
                             validation_RMSE_mm=best["validation_RMSE_mm"], N=len(val),
                             legacy_tip_change_10_10_0_mm=change))
        folder.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(folder / "comparison.csv", index=False)
        v2.save_json(folder / "validation.json", {"comparison": rows, "registrations": choices, "units": UNITS})
        seal(folder, context)
    print((folder / "comparison.csv").read_text().strip())


def frozen(hashes, variant=None, rationale=None):
    context = validation_context(hashes)
    validation = OUT / "validation"
    require(sealed(validation, context), "Run compare before freezing")
    context["comparison_sha256"] = digest(validation / "manifest.json")
    results = load(validation / "validation.json")
    if not sealed(FREEZE, context):
        require(variant in pcc.VARIANTS and rationale and rationale.strip(), "Explicit freeze and rationale required")
        FREEZE.mkdir(parents=True)
        v2.save_json(FREEZE / "geometry.json", {**context, **results, "geometry": variant,
                     "assumption": pcc.VARIANTS[variant], "rationale": rationale.strip(),
                     "selection": "construction assumptions and random validation only", "hash_policy": POLICY})
        seal(FREEZE, context)
    record = load(FREEZE / "geometry.json")
    chosen = record["geometry"]
    require(chosen in pcc.VARIANTS and record["comparison"] == results["comparison"] and
            record["rationale"].strip(), "Invalid geometry freeze")
    if variant is not None:
        require(chosen == variant and record["rationale"] == rationale.strip(), "Existing freeze differs")
    return {"geometry": chosen, "freeze_sha256": digest(FREEZE / "geometry.json")}


def corrected_paths(choice):
    version = "phase6_geometry_corrected/" + choice["geometry"]
    return FINAL_RESULTS / version, ROOT / "artifacts" / version


def verify_run(name, choice, hashes, groups):
    results, models = corrected_paths(choice)
    folder, model = results / name, models / name
    provenance = load(folder / "provenance.json")
    verify(model / "metadata.json", provenance["model_metadata_sha256"], POLICY)
    meta = load(model / "metadata.json")
    verify(folder / "registration.json", meta["registration_sha256"], POLICY)
    reg = load(folder / "registration.json")
    for item in (meta, provenance, reg):
        require(item["hash_policy"] == POLICY and all(item[k] == v for k, v in choice.items()),
                f"Wrong geometry: {name}")
    require(meta["version"] == provenance["version"] == v2.VERSION and meta["experiment"] == name
            and meta["seed"] == SEED and meta["epochs_max"] == 300
            and all(meta["hashes"][k] == hashes[k] for k in ("flagged_sha256", "split_sha256", "source_sha256"))
            and meta["split"] == load(v2.DEFAULT_SPLITS / f"{name}.json"), f"Wrong experiment: {name}")
    for ids, key1, key2 in zip(groups, ("fit_ids", "validation_ids", "test_ids"),
                               ("fit_ids", "selection_ids", "test_ids")):
        require(ids.tolist() == meta[key1] == reg[key2], f"Wrong split: {name}")
    if name == "random":
        expected = load(FREEZE / "geometry.json")["registrations"][choice["geometry"]]
        selected = reg["selected"]
        require(all(selected[k] == expected[k] for k in ("method", "order")) and
                all(np.allclose(selected[k], expected[k], atol=1e-9, rtol=0)
                    for k in ("row_rotation", "translation_mm", "validation_RMSE_mm")),
                "Selected registration differs from validation")
    for filename, expected in provenance["model_file_sha256"].items():
        verify(model / filename, expected, POLICY)
    for stem in ("predictions", "metrics"):
        verify(folder / f"{stem}.csv", provenance[f"{stem}_sha256"], POLICY)
    return digest(folder / "provenance.json")


def completed(choice):
    results, _ = corrected_paths(choice)
    paths = [results / name / "provenance.json" for name in v2.EXPERIMENTS]
    paths += [results / "all_metrics.csv", results / "random_qa.csv"]
    return dict(**choice, files={path.relative_to(results).as_posix(): digest(path) for path in paths})


def rebuild():
    choice = frozen(checked_inputs()[2])
    results, models = corrected_paths(choice)
    gate = OUT / "corrected"
    if gate.exists():
        sealed(gate, completed(choice))
    # Check every archived split and any existing run before starting a costly fit.
    for name in v2.EXPERIMENTS:
        _, groups, hashes = checked_inputs(name)
        if (results / name).exists() or (models / name).exists():
            verify_run(name, choice, hashes, groups)
    if gate.exists():
        print("Verified corrected Phase 6:", results)
        return
    for name in v2.EXPERIMENTS:
        frame, groups, hashes = checked_inputs(name)
        if not (results / name).exists() and not (models / name).exists():
            print(f"Corrected Phase 6: {name}", flush=True)
            v2.run_one(name, v2.DEFAULT_DATA, v2.DEFAULT_SPLITS, results, models, SEED, 300, **choice)
        verify_run(name, choice, hashes, groups)
        if name == "random":
            rows = pd.read_csv(results / name / "predictions.csv")
            require(np.array_equal(rows.is_outlier, frame.loc[groups[2], "is_outlier"]), "QA flags differ")
            flagged_table(rows).to_csv(results / "random_qa.csv", index=False)
    v2.report(v2.DEFAULT_DATA, v2.DEFAULT_SPLITS, results, models, **choice)
    gate.mkdir(parents=True)
    v2.save_json(gate / "protocols.json", completed(choice))
    seal(gate, completed(choice))
    print("Corrected Phase 6:", results)


def sample_ids(test):
    require(len(test) == SIZES[2] and len(np.unique(test)) == len(test), "Wrong test population")
    return np.random.default_rng(SEED).choice(test, size=N, replace=False)


def targets(frame, groups, hashes, choice, create=False):
    require(sealed(OUT / "corrected", completed(choice)), "Finish the seven protocols first")
    context = dict(**choice, **hashes, seed=SEED, n=N, sampling=SAMPLE, units=UNITS,
                   models_sha256=verify_run("random", choice, hashes, groups))
    ids = sample_ids(groups[2])
    table = frame.loc[ids, ["row_id"] + XYZ].rename(columns=dict(zip(XYZ, ("target_x", "target_y", "target_z"))))
    table = table.reset_index(drop=True).rename(columns={"row_id": "target_id"})
    table.insert(0, "target_index", np.arange(N))
    directory = OUT / "targets"
    if not sealed(directory, context):
        require(create, "Prepare targets first")
        directory.mkdir(parents=True)
        table.to_csv(directory / "targets.csv", index=False)
        v2.save_json(directory / "settings.json", context)
        seal(directory, context)
    saved = pd.read_csv(directory / "targets.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(saved, table, check_exact=True, check_dtype=False)
    return saved, dict(**context, targets_sha256=digest(directory / "targets.csv"))
