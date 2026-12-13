"""Independent stages: select first, persist commands, then attach references."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import RBFInterpolator

from continuum_robot.common.integrity import digest
from continuum_robot.common.synthetic_validation_common import error_metrics
from continuum_robot.gui.model_adapter import PhysicalForward
from . import protocol as p
from . import selection as ik

U = ["u1_mm", "u2_mm", "u3_mm"]
TARGET = ["target_x", "target_y", "target_z"]
METHODS = {"A": ("PCC", "FFNN", "KNN"), "B": ("PCC", "FFNN")}
EQUAL = 1e-6
ZERO = 1e-9
S_DIR = p.ART / "surrogate"
S_EVAL = p.OUT / "surrogate"
S_CONFIG = dict(kernel="linear", degree=0, neighbors=[12, 32], smoothing=[0., 0.02],
                inputs="u [mm], no scaling", outputs="absolute measured XYZ [assumed mm]",
                selection="min validation spatial RMSE; ties prefer fewer neighbours then smaller smoothing")


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def surrogate_context(context):
    return dict(**context, surrogate=S_CONFIG, scipy=scipy.__version__,
                training_code=digest(p.BASE / "phase7/experiments.py"))


def train_s(frame, groups, context):
    lineage = surrogate_context(context)
    if not p.sealed(S_DIR, lineage):
        train, val = (frame.loc[ids] for ids in groups[:2])
        x, y = train[p.INPUTS].to_numpy(float)/10, train[p.XYZ].to_numpy(float)
        xv, yv = val[p.INPUTS].to_numpy(float)/10, val[p.XYZ].to_numpy(float)
        trials, best, best_score = [], None, np.inf
        for neighbors in S_CONFIG["neighbors"]:
            for smoothing in S_CONFIG["smoothing"]:
                model = RBFInterpolator(x, y, neighbors=neighbors, smoothing=smoothing,
                                        kernel=S_CONFIG["kernel"], degree=S_CONFIG["degree"])
                metrics = error_metrics(model(xv) - yv)
                trials.append(dict(neighbors=neighbors, smoothing=smoothing, **metrics))
                if metrics["RMSE_norm"] < best_score:
                    best_score, best, chosen = metrics["RMSE_norm"], model, trials[-1]
        p.require(best is not None, "No finite validation score")
        S_DIR.mkdir(parents=True)
        joblib.dump(best, S_DIR / "S.joblib")
        pd.DataFrame(trials).to_csv(S_DIR / "validation.csv", index=False)
        p.v2.save_json(S_DIR / "metadata.json", dict(**lineage, chosen=chosen,
                       train_ids=groups[0].tolist(), validation_ids=groups[1].tolist(),
                       model_sha256=digest(S_DIR / "S.joblib")))
        p.seal(S_DIR, lineage)
    print("S validation:", p.load(S_DIR / "metadata.json")["chosen"])


def s_lineage(context):
    p.require(p.sealed(S_DIR, surrogate_context(context)), "Run train-s first")
    return dict(**context, surrogate_sha256=digest(S_DIR / "manifest.json"))


def test_s(frame, groups, context):
    lineage = s_lineage(context)
    if not p.sealed(S_EVAL, lineage):
        test = frame.loc[groups[2]]
        model = joblib.load(S_DIR / "S.joblib")
        metrics = error_metrics(model(test[p.INPUTS].to_numpy(float)/10) - test[p.XYZ].to_numpy(float))
        S_EVAL.mkdir(parents=True)
        pd.DataFrame([metrics]).to_csv(S_EVAL / "metrics.csv", index=False)
        p.v2.save_json(S_EVAL / "summary.json", dict(**lineage, metrics=metrics, reference="measured test XYZ"))
        p.seal(S_EVAL, lineage)
    print((S_EVAL / "metrics.csv").read_text().strip())


def plan(kind, context, smoke):
    settings = ({"candidates": 4538, "tie": "lexicographic raw commands", "equal_mm": EQUAL, "zero_mm": ZERO}
                if kind == "A" else ik.SETTINGS)
    return dict(**context, experiment=kind, smoke=smoke, settings=settings,
                methods=list(METHODS[kind]), scipy=scipy.__version__, numpy=np.__version__,
                implementation=p.sources("phase7/selection.py", "phase7/experiments.py", "phase4/inverse_kinematics.py",
                                         "gui/model_adapter.py", "phase3/train_nn.py"))


def select(kind, target_xyz, model, candidates=None):
    """Only anonymous numerical arrays and forward predictions cross the IK boundary."""
    rows = []
    for method in METHODS[kind]:
        if kind == "A":
            predicted = model.predict(candidates, method)
        else:
            def forward(u):
                return model.predict(u, method)[0]
        for order, point in enumerate(target_xyz):
            result = (ik.discrete(point, candidates, predicted) if kind == "A"
                      else ik.continuous(point, forward))
            rows.append(dict(target_index=order, method=method, **result))
    return pd.DataFrame(rows)


def root(kind, smoke):
    return (p.OUT / "smoke" if smoke else p.OUT) / f"experiment_{kind.lower()}"


def check_predictors(choice):
    """Compare reloads with stored predictions, never with the measured response."""
    results, models = p.corrected_paths(choice)
    model = PhysicalForward("random", results, models, **choice)
    columns = p.INPUTS + [f"{axis}_{name}" for name in METHODS["A"] for axis in "xyz"]
    rows = pd.read_csv(results / "random/predictions.csv", usecols=columns, nrows=8, float_precision="round_trip")
    commands = rows[p.INPUTS].to_numpy(float)/10
    for name in METHODS["A"]:
        expected = rows[[f"{axis}_{name}" for axis in "xyz"]].to_numpy(float)
        np.testing.assert_allclose(model.predict(commands, name), expected, atol=1e-5, rtol=0)


def freeze_plan(kind, context, smoke):
    lineage = plan(kind, context, smoke)
    base = root(kind, smoke)
    config = base / "settings"
    if not p.sealed(config, lineage):
        config.mkdir(parents=True)
        p.v2.save_json(config / "frozen.json", lineage)
        p.seal(config, lineage)


def select_stage(kind, raw_commands, targets, choice, context, smoke):
    lineage = plan(kind, context, smoke)
    base = root(kind, smoke)
    p.require(p.sealed(base / "settings", lineage), "Missing plan: run targets first")
    folder = base / "selection"
    if not p.sealed(folder, lineage):
        candidates = None
        if kind == "A":
            p.check_commands(raw_commands)
            p.require(len(raw_commands) == 4538, "Wrong candidate set")
            candidates = raw_commands[np.lexsort(raw_commands.T[::-1])] / 10
        model = PhysicalForward("random", *p.corrected_paths(choice), **choice)
        commands = select(kind, targets[TARGET].to_numpy(float), model, candidates)
        folder.mkdir(parents=True)
        commands.to_csv(folder / "commands.csv", index=False)
        p.seal(folder, lineage)
    print("Saved selections:", folder / "commands.csv")


def paired_counts(delta):
    return {"improved": int((delta > EQUAL).sum()), "worsened": int((delta < -EQUAL).sum()),
            "equal": int((np.abs(delta) <= EQUAL).sum())}


def recorded(rows, test):
    lookup = test.set_index(p.INPUTS, verify_integrity=True)
    raw = rows[U].to_numpy(float)*10
    p.require(np.allclose(raw, np.rint(raw), atol=1e-10, rtol=0), "Non-grid candidate")
    hit = lookup.loc[pd.MultiIndex.from_arrays(np.rint(raw).astype(int).T)]
    rows["candidate_id"] = hit.row_id.to_numpy()
    rows["exact_retrieval"] = rows.candidate_id == rows.target_id
    rows["reference_source"] = "recorded test observation"
    measured = hit[p.XYZ].to_numpy(float)
    rows[["recorded_x", "recorded_y", "recorded_z"]] = measured
    rows["recorded_error_mm"] = np.linalg.norm(measured - rows[TARGET].to_numpy(float), axis=1)
    rows["zero_error"] = rows.recorded_error_mm <= ZERO
    errors = rows.pivot(index="target_index", columns="method", values="recorded_error_mm")
    rows["improvement_mm"] = rows.target_index.map(errors.PCC) - rows.recorded_error_mm
    paired, examples = [], []
    for method in METHODS["A"][1:]:
        delta = errors.PCC - errors[method]
        paired.append(dict(method=method, **paired_counts(delta)))
        for kind, subset in (("improvement", delta[delta > EQUAL]), ("deterioration", delta[delta < -EQUAL])):
            if not subset.empty:
                order = subset.abs().idxmax()
                example = rows.loc[rows.target_index == order].copy()
                example["comparison"], example["case"] = method, kind
                examples.append(example)
    empty = rows.iloc[:0].assign(comparison="", case="")
    return pd.DataFrame(paired), pd.concat(examples or [empty], ignore_index=True)


def estimated(rows, surrogate):
    rows["reference_source"] = "independent surrogate S (not measured)"
    mask = rows.valid & rows.converged
    columns = ["estimated_x", "estimated_y", "estimated_z"]
    rows[columns + ["estimated_error_mm"]] = np.nan
    if mask.any():
        pred = surrogate(rows.loc[mask, U].to_numpy(float))
        p.require(np.isfinite(pred).all(), "Nonfinite surrogate output")
        rows.loc[mask, columns] = pred
        rows.loc[mask, "estimated_error_mm"] = np.linalg.norm(pred - rows.loc[mask, TARGET].to_numpy(float), axis=1)


def metrics(kind, rows):
    output = []
    for method, group in rows.groupby("method", sort=False):
        col = "recorded_error_mm" if kind == "A" else "estimated_error_mm"
        e = group[col].dropna().to_numpy(float)
        n = len(group)
        p.require(np.isfinite(e).all(), "Nonfinite IK errors")
        values = dict(method=method, attempted=n, scored=len(e),
                      mean_mm=float(e.mean()) if len(e) else None,
                      median_mm=float(np.median(e)) if len(e) else None,
                      RMSE_mm=float(np.sqrt(np.mean(e**2))) if len(e) else None,
                      P95_mm=float(np.percentile(e, 95)) if len(e) else None,
                      max_mm=float(e.max()) if len(e) else None,
                      success_le_1mm=float((e <= 1.).sum()/n))
        if kind == "A":
            p.require(len(e) == n, "Incomplete recorded responses")
            values.update(exact_rate=float(group.exact_retrieval.mean()), zero_rate=float(group.zero_error.mean()))
        else:
            values.update(valid=int(group.valid.sum()), converged=int(group.converged.sum()),
                          failed=n-len(e), boundary=int(group.boundary.eq(True).sum()),
                          convergence_rate=len(e)/n)
        output.append(values)
    return output


def scoring_context(kind, context, smoke):
    base = root(kind, smoke)
    lineage = plan(kind, context, smoke)
    p.require(p.sealed(base / "settings", lineage) and p.sealed(base / "selection", lineage),
              f"Run select-{kind.lower()} first")
    if kind == "B":
        s_context = s_lineage(context)
        p.require(p.sealed(S_EVAL, s_context), "Run test-s before scoring B")
        lineage["surrogate_sha256"] = s_context["surrogate_sha256"]
    return dict(**lineage, commands_sha256=digest(base / "selection/commands.csv"))


def score_stage(kind, targets, test, context, smoke, repeat=None):
    lineage = scoring_context(kind, context, smoke)
    base = root(kind, smoke)
    folder = base / ("evaluation" if repeat is None else f"repeat_{repeat}")
    if not p.sealed(folder, lineage):
        rows = csv(base / "selection/commands.csv").merge(targets, on="target_index", validate="many_to_one")
        expected = {(i, m) for i in range(len(targets)) for m in METHODS[kind]}
        p.require(len(rows) == len(expected) and set(zip(rows.target_index, rows.method)) == expected,
                  "Incomplete or duplicate selections")
        rows["geometry"] = context["geometry"]
        rows["split_sha256"] = context["split_sha256"]
        rows["freeze_sha256"] = context["freeze_sha256"]
        rows["selection_sha256"] = lineage["commands_sha256"]
        summary = dict(**lineage, rows=len(rows), denominator="success <=1 mm / all attempts")
        if kind == "A":
            paired, examples = recorded(rows, test)
            summary["paired"] = paired.to_dict("records")
            summary["examples"] = "largest absolute signed change per direction, earliest order on ties"
            summary["interpretation"] = "Zero error may reuse the identical observation; not repeatability."
        else:
            estimated(rows, joblib.load(S_DIR / "S.joblib"))
            summary["interpretation"] = "S estimates only. Error summaries on converged valid commands."
            summary["surrogate_test_RMSE_mm"] = p.load(S_EVAL / "summary.json")["metrics"]["RMSE_norm"]
        summary["metrics"] = metrics(kind, rows)
        folder.mkdir(parents=True)
        rows.to_csv(folder / "results.csv", index=False)
        pd.DataFrame(summary["metrics"]).to_csv(folder / "metrics.csv", index=False)
        if kind == "A":
            paired.to_csv(folder / "paired.csv", index=False)
            examples.to_csv(folder / "examples.csv", index=False)
            print(paired.to_string(index=False))
        p.v2.save_json(folder / "summary.json", summary)
        p.seal(folder, lineage)
    print((folder / "metrics.csv").read_text().strip())
