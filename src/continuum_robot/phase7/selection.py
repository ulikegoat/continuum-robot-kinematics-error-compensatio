"""Prediction-only command selection. No row IDs, observation tables or surrogate."""
from __future__ import annotations

import numpy as np

from continuum_robot.phase4 import inverse_kinematics as phase4

PLANES = ((0, 1), (0, 2), (1, 2))
STARTS = ((2., 2.), (8., 2.), (2., 8.), (8., 8.))
BOUNDARY_TOL = 1e-6
SETTINGS = dict(planes=[list(p) for p in PLANES], starts_mm=[list(p) for p in STARTS],
                bounds_mm=[0., 10.], max_nfev=120, jac_eps=1e-4, xtol=1e-10, ftol=1e-10,
                gtol=1e-10, solver="scipy.least_squares/trf, Phase 4 bounded numerical Jacobian",
                boundary_tolerance_mm=BOUNDARY_TOL, tie="first plane then first start",
                success="valid and converged and estimated error <= 1 mm / all attempts")


def vector(prefix, values):
    return {f"{prefix}_{axis}": float(value) for axis, value in zip("xyz", values)}


def command(u):
    return {f"u{i+1}_mm": float(v) for i, v in enumerate(u)}


def discrete(target_xyz, candidates, predicted):
    """Candidates are already in lexicographic command order; argmin keeps first tie."""
    distances = np.linalg.norm(predicted - target_xyz, axis=1)
    if not np.isfinite(distances).all():
        raise ValueError("Invalid prediction")
    i = int(np.argmin(distances))
    return {**command(candidates[i]), **vector("predicted", predicted[i]),
            "predicted_distance_mm": float(distances[i])}


def continuous(target_xyz, forward):
    if phase4.least_squares is None:
        raise RuntimeError("Frozen protocol requires SciPy")
    cfg = phase4.IKConfig(dl_min=0., dl_max=10., max_nfev=SETTINGS["max_nfev"], jac_eps=SETTINGS["jac_eps"])
    best = None
    nfev, calls, exceptions = 0, 0, []
    attempted = 0

    def counted(u):
        nonlocal calls
        calls += 1
        return forward(u)

    for plane in PLANES:
        for start in STARTS:
            attempted += 1
            info = {}
            try:
                u, evaluations, success, solver = phase4.solve_active_set(
                    target_xyz, counted, plane, phase4.dl_from_vars(np.asarray(start), plane), cfg,
                    bounded_jacobian=True, diagnostics=info)
                nfev += evaluations
                if (not np.isfinite(u).all() or (u < 0).any() or (u > 10).any()
                        or np.count_nonzero(u) > 2 or u[3-sum(plane)] != 0):
                    raise ValueError("Inadmissible optimizer return")
                pred = counted(u)
                distance = float(np.linalg.norm(pred - target_xyz))
                if not np.isfinite(distance):
                    raise ValueError("Nonfinite objective")
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                exceptions.append(str(exc))
                continue
            if best is None or distance < best["predicted_distance_mm"]:
                q = u[list(plane)]
                best = {**command(u), **vector("predicted", pred), "predicted_distance_mm": distance,
                        "valid": True, "converged": bool(success), "solver": solver,
                        "plane": "+".join(f"u{i+1}" for i in plane), "start_mm": str(start),
                        "status": info["status"], "selected_nfev": evaluations,
                        "boundary": bool(((q <= BOUNDARY_TOL) | (q >= 10 - BOUNDARY_TOL)).any()),
                        "failure_reason": "" if success else info["message"]}
    if best is None:
        best = {**command([np.nan]*3), **vector("predicted", [np.nan]*3),
                "predicted_distance_mm": None, "valid": False, "converged": False,
                "solver": "scipy.least_squares", "plane": None, "start_mm": None, "status": None,
                "selected_nfev": None, "boundary": None, "failure_reason": "No valid return"}
    return {**best, "iterations": None, "starts": attempted, "completed_starts_nfev": nfev,
            "forward_calls": calls, "start_failures": len(exceptions),
            "start_errors": "; ".join(dict.fromkeys(exceptions))}
