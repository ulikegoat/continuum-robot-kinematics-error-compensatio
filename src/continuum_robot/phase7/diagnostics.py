"""Versioned Experiment B: retain the sealed v1 implementation as the control."""
import joblib
import numpy as np
import pandas as pd

from . import experiments as e
from . import protocol as p
from . import selection as ik
from ..phase4 import inverse_kinematics as phase4

BASE = p.OUT / "experiment_b_v2"
CONTROL = e.root("B", False) / "evaluation"
ITERATIONS = "Selected start: completed outer TRF iterations (callback nit); initial point is iteration 0"
ATOL = 1e-6


def tracked_start(target, forward, plane, start, cfg):
    """Same bounded TRF problem as Phase 4, with a read-only SciPy callback."""
    iterations = 0

    def observe(intermediate_result):
        nonlocal iterations
        # The parameter name requests OptimizeResult rather than just x from SciPy.
        if getattr(intermediate_result, "nit", None) != iterations + 1:
            raise TypeError("TRF did not report sequential outer iterations")
        iterations = int(intermediate_result.nit)

    def residual(q):
        return forward(phase4.dl_from_vars(q, plane)) - target

    result = phase4.least_squares(
        residual, np.asarray(start, dtype=float), method="trf",
        jac=lambda q: phase4.numerical_jacobian(q, residual, cfg),
        bounds=(cfg.dl_min, cfg.dl_max), max_nfev=cfg.max_nfev,
        xtol=ik.SETTINGS["xtol"], ftol=ik.SETTINGS["ftol"], gtol=ik.SETTINGS["gtol"],
        callback=observe)
    if result.nfev > 1 and not iterations:
        raise TypeError("Missing TRF iteration callbacks")
    return phase4.dl_from_vars(result.x, plane), result, iterations


def continuous(target, forward):
    # Keep selection.py byte-identical: its SHA-256 is part of BOTH original plans.
    cfg = phase4.IKConfig(dl_min=ik.SETTINGS["bounds_mm"][0], dl_max=ik.SETTINGS["bounds_mm"][1],
                          max_nfev=ik.SETTINGS["max_nfev"], jac_eps=ik.SETTINGS["jac_eps"])
    best = None
    calls = nfev = starts = 0
    exceptions = []

    def counted(u):
        nonlocal calls
        calls += 1
        return forward(u)

    for plane in ik.PLANES:
        for start in ik.STARTS:
            starts += 1
            try:
                u, result, nit = tracked_start(target, counted, plane, start, cfg)
                nfev += int(result.nfev)
                if (not np.isfinite(u).all() or (u < cfg.dl_min).any() or (u > cfg.dl_max).any()
                        or u[3 - sum(plane)] != 0):
                    raise ValueError("Inadmissible optimizer return")
                pred = counted(u)
                distance = float(np.linalg.norm(pred - target))
                if not np.isfinite(distance):
                    raise ValueError("Nonfinite objective")
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                exceptions.append(str(exc))
                continue
            if best is None or distance < best["predicted_distance_mm"]:
                q = u[list(plane)]
                best = {**ik.command(u), **ik.vector("predicted", pred), "predicted_distance_mm": distance,
                        "valid": True, "converged": bool(result.success), "solver": "scipy.least_squares",
                        "plane": "+".join(f"u{i+1}" for i in plane), "start_mm": str(start),
                        "status": int(result.status), "selected_nfev": int(result.nfev), "iterations": nit,
                        "boundary": bool(((q <= ik.BOUNDARY_TOL) | (q >= cfg.dl_max - ik.BOUNDARY_TOL)).any()),
                        "failure_reason": "" if result.success else str(result.message)}
    if best is None:
        best = {**ik.command([np.nan]*3), **ik.vector("predicted", [np.nan]*3),
                "predicted_distance_mm": None, "valid": False, "converged": False,
                "solver": "scipy.least_squares", "plane": None, "start_mm": None, "status": None,
                "selected_nfev": None, "iterations": None, "boundary": None, "failure_reason": "No valid return"}
    return {**best, "starts": starts, "completed_starts_nfev": nfev, "forward_calls": calls,
            "start_failures": len(exceptions), "start_errors": "; ".join(dict.fromkeys(exceptions))}


def plan(context):
    original = e.plan("B", context, False)
    p.require(p.sealed(e.root("B", False) / "settings", original), "Missing frozen B settings")
    return dict(**original, version=2, iterations=ITERATIONS, comparison_atol_mm=ATOL,
                diagnostics_code=p.sources("phase7/diagnostics.py", "phase7/selection_inputs.py",
                                           "phase7/__main__.py"))


def select(target_xyz, choice, context):
    lineage = plan(context)
    settings = BASE / "settings"
    if not p.sealed(settings, lineage):
        settings.mkdir(parents=True)
        p.v2.save_json(settings / "frozen.json", lineage)
        p.seal(settings, lineage)
    folder = BASE / "selection"
    if not p.sealed(folder, lineage):
        model = e.PhysicalForward("random", *p.corrected_paths(choice), **choice)
        rows = []
        for method in e.METHODS["B"]:
            def forward(u):
                return model.predict(u, method)[0]

            for index, point in enumerate(target_xyz):
                rows.append(dict(target_index=index, method=method, **continuous(point, forward)))
                if (index + 1) % 50 == 0:
                    print(method, index + 1, "/", len(target_xyz), flush=True)
        folder.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(folder / "commands.csv", index=False)
        p.seal(folder, lineage)
    print("B v2 selections:", folder / "commands.csv")


def scoring_context(context):
    lineage = plan(context)
    p.require(p.sealed(BASE / "settings", lineage) and p.sealed(BASE / "selection", lineage),
              "Run select-b-v2 first")
    surrogate = e.s_lineage(context)
    p.require(p.sealed(e.S_EVAL, surrogate), "Missing evaluated S")
    return dict(**lineage, surrogate_sha256=surrogate["surrogate_sha256"],
                commands_sha256=p.digest(BASE / "selection/commands.csv"))


def score(targets, context, repeat=None):
    lineage = scoring_context(context)
    folder = BASE / ("evaluation" if repeat is None else f"repeat_{repeat}")
    if not p.sealed(folder, lineage):
        rows = e.csv(BASE / "selection/commands.csv").merge(targets, on="target_index", validate="many_to_one")
        expected = {(i, m) for i in range(p.N) for m in e.METHODS["B"]}
        p.require(len(rows) == len(expected) and set(zip(rows.target_index, rows.method)) == expected,
                  "Incomplete B v2 commands")
        for field in ("geometry", "split_sha256", "freeze_sha256"):
            rows[field] = context[field]
        rows["selection_sha256"] = lineage["commands_sha256"]
        e.estimated(rows, joblib.load(e.S_DIR / "S.joblib"))
        metrics = e.metrics("B", rows)
        folder.mkdir(parents=True)
        rows.to_csv(folder / "results.csv", index=False)
        pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
        p.v2.save_json(folder / "summary.json", dict(
            **lineage, rows=len(rows), metrics=metrics, denominator="success <=1 mm / all attempts",
            interpretation="S estimates only; errors on valid converged commands, not physical trials.",
            surrogate_test_RMSE_mm=p.load(e.S_EVAL / "summary.json")["metrics"]["RMSE_norm"]))
        p.seal(folder, lineage)
    print((folder / "metrics.csv").read_text().strip())


def compare_rows(old, new, old_metrics, new_metrics):
    keys = ["target_index", "target_id", "method"]
    a, b = [df.set_index(keys, verify_integrity=True).sort_index() for df in (old, new)]
    p.require(a.index.equals(b.index) and a[e.TARGET].equals(b[e.TARGET]), "Different B targets")
    nit = b.loc[b.valid, "iterations"]
    p.require(nit.notna().all() and (nit >= 0).all() and (nit % 1 == 0).all()
              and (nit < b.loc[b.valid, "selected_nfev"]).all(), "Invalid selected TRF iterations")
    summary = {"rows": len(b), "iterations_present": len(nit),
               "iterations_min": int(nit.min()), "iterations_max": int(nit.max())}
    checks = []
    for label, cols in (("command", e.U), ("prediction", ["predicted_distance_mm"]),
                        ("estimated_error", ["estimated_error_mm"])):
        delta = (a[cols] - b[cols]).abs()
        summary[f"max_abs_{label}_delta_mm"] = float(delta.max().max())
        checks.append(np.allclose(a[cols], b[cols], atol=ATOL, rtol=0, equal_nan=True))
    for col in ("valid", "converged", "status", "boundary", "plane", "start_mm", "selected_nfev",
                "starts", "forward_calls", "completed_starts_nfev", "start_failures"):
        changed = ~(a[col].eq(b[col]) | (a[col].isna() & b[col].isna()))
        summary[f"changed_{col}"] = int(changed.sum())
        checks.append(not changed.any())
    x, y = [df.set_index("method", verify_integrity=True).sort_index() for df in (old_metrics, new_metrics)]
    p.require(x.index.equals(y.index) and x.columns.equals(y.columns), "Different B metric schema")
    delta = (x - y).abs()
    summary["max_abs_metric_deltas"] = delta.max().to_dict()
    for col in x.columns:
        checks.append(np.allclose(x[col], y[col], atol=ATOL if col.endswith("_mm") else 0,
                                  rtol=0, equal_nan=True))
    summary["equivalent"] = all(checks) and len(nit) == len(b)
    return summary


def compare(context):
    folder = BASE / "evaluation"
    p.require(p.sealed(CONTROL, e.scoring_context("B", context, False)), "Missing B control")
    p.require(p.sealed(folder, scoring_context(context)), "Run score-b-v2 first")
    lineage = dict(control=p.digest(CONTROL / "manifest.json"), v2=p.digest(folder / "manifest.json"),
                   atol_mm=ATOL, rtol=0)
    result = BASE / "comparison"
    if not p.sealed(result, lineage):
        summary = compare_rows(e.csv(CONTROL / "results.csv"), e.csv(folder / "results.csv"),
                               e.csv(CONTROL / "metrics.csv"), e.csv(folder / "metrics.csv"))
        p.require(summary["rows"] == p.N * len(e.METHODS["B"]), "Unexpected B row count")
        result.mkdir(parents=True)
        p.v2.save_json(result / "comparison.json", dict(**lineage, **summary))
        p.seal(result, lineage)
    summary = p.load(result / "comparison.json")
    print(summary)
    p.require(summary["equivalent"], "B changed: inspect comparison.json before reporting")
    return summary
