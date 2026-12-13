"""Small offline invariants. No training, benchmark or measured robot required."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from continuum_robot.common.integrity import POLICY, digest, verify
from continuum_robot.kinematics import pcc_model as pcc


@pytest.mark.parametrize("geometry", ["A", "B"])
@pytest.mark.parametrize("u", [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 1e-10, 0), (0, 6, 9)])
def test_pcc_arc(geometry, u):
    phi, kappa, theta = pcc.pcc_phi_kappa_theta(*u, geometry=geometry)
    s = pcc.L if geometry == "A" else pcc.L - np.mean(u)
    x, y, z, angle = pcc.pcc_shape(*u, geometry=geometry)
    curve = np.column_stack((x, y, z))
    forward = pcc.pcc_forward(*u, geometry=geometry)
    assert np.isfinite(curve).all() and np.isfinite([phi, kappa, theta, *forward]).all()
    assert theta == pytest.approx(kappa*s, abs=1e-15)
    assert angle == forward[3] == theta
    np.testing.assert_allclose(curve[-1], forward[:3], atol=1e-12)
    np.testing.assert_allclose(pcc.endpoints([u], geometry)[0], forward[:3], atol=1e-12)
    # Twice the base-to-tip chord angle to the initial tangent equals the arc angle.
    assert 2*np.arctan2(np.hypot(x[-1], y[-1]), z[-1]) == pytest.approx(theta, abs=1e-15)
    if not any(u):
        np.testing.assert_allclose(curve[:, :2], 0.)
        np.testing.assert_allclose(z, np.linspace(0, 110, len(z)))
    else:
        assert kappa > 0
        if max(u) > 1e-6:
            assert phi == pytest.approx(pcc.pcc_phi_kappa_theta(*u)[0], abs=1e-6)
        else:
            assert theta == pytest.approx(2*max(u)/(3*pcc.d), rel=1e-12, abs=1e-20)


def test_historical_arc_and_display():
    from continuum_robot.gui.model_adapter import _legacy_arc_degrees
    u = [10., 10., 0.]
    x, y, z, old_angle = pcc.pcc_forward(*u)
    actual = 2*np.arctan2(np.hypot(x, y), z)
    assert old_angle == pytest.approx(4/3)
    assert actual != pytest.approx(old_angle)
    assert _legacy_arc_degrees(u) == pytest.approx(np.degrees(actual))
    for variant in pcc.VARIANTS:
        assert not np.allclose(pcc.endpoints(u, variant), [x, y, z])


def test_trusted_legacy_text_and_binary(tmp_path):
    path = tmp_path / "table.csv"
    first = b"x,y\r\n1.0,2 \r\n"
    historical = sha256(first).hexdigest()
    path.write_bytes(first)
    canonical = digest(path)
    path.write_bytes(first.replace(b"\r\n", b"\n"))
    verify(path, canonical, POLICY)
    verify(path, historical)
    with pytest.raises(ValueError):
        verify(path, historical, POLICY)
    for changed in (b"x,y\n1.1,2 \n", b"x,y\n1.0,2\n", b"x,y\n1,2 \n"):
        path.write_bytes(changed)
        assert digest(path) != canonical
        with pytest.raises(ValueError):
            verify(path, historical)
    path = tmp_path / "model.pt"
    path.write_bytes(first)
    assert digest(path) == historical
    path.write_bytes(first.replace(b"\r\n", b"\n"))
    with pytest.raises(ValueError):
        verify(path, historical)


def test_archived_split_and_sampling():
    from continuum_robot.phase7 import protocol as p
    from continuum_robot.phase5.review_v2 import DEFAULT_OUTPUT
    archive = p.load(DEFAULT_OUTPUT / "random/provenance.json")
    verify(p.SPLIT, archive["split_sha256"], archive.get("hash_policy"))
    split = p.load(p.SPLIT)
    groups = [split[k] for k in ("train", "validation", "test")]
    assert tuple(map(len, groups)) == p.SIZES
    assert len(set().union(*groups)) == sum(p.SIZES)
    ids = p.sample_ids(groups[2])
    assert len(set(ids)) == 500 and set(ids) <= set(groups[2])
    np.testing.assert_array_equal(ids, np.random.default_rng(42).choice(groups[2], 500, replace=False))


def test_stale_stage_rejected(tmp_path):
    from continuum_robot.phase7 import protocol as p
    f = tmp_path / "settings.json"
    f.write_text('{"value":1}')
    p.seal(tmp_path, {"geometry": "A"})
    assert p.sealed(tmp_path, {"geometry": "A"})
    with pytest.raises(ValueError):
        p.sealed(tmp_path, {"geometry": "B"})
    f.write_text('{"value":2}')
    with pytest.raises(ValueError):
        p.sealed(tmp_path, {"geometry": "A"})


def test_discrete_ties_and_scoring():
    from continuum_robot.phase7 import experiments as e
    candidates = np.array([[0, 1, 0], [1, 0, 0]], float)
    target = np.zeros(3)
    predicted = np.array([[1., 0, 0], [-1., 0, 0]])
    picked = e.ik.discrete(target, candidates, predicted)
    assert picked["u1_mm"] == 0 and picked["predicted_distance_mm"] == 1
    rows = pd.DataFrame([dict(**picked, method=m, target_index=0, target_id=11,
                              target_x=0., target_y=0., target_z=0.) for m in e.METHODS["A"]])
    test = pd.DataFrame([[10, 0, 10, 0, 3., 4., 0.], [11, 10, 0, 0, 0., 0., 0.]],
                        columns=["row_id", *e.p.INPUTS, *e.p.XYZ])
    e.recorded(rows, test)
    assert (rows.recorded_error_mm == 5).all() and not rows.exact_retrieval.any()
    assert e.paired_counts(np.array([-2., -1e-6, 1e-6, 2.])) == dict(improved=1, equal=2, worsened=1)


def test_same_planes_starts_ties_and_failures(monkeypatch):
    from continuum_robot.phase7 import experiments as e
    calls = []

    def stub(target, fn, active, start, cfg, **options):
        calls.append((active, tuple(start)))
        options["diagnostics"].update(status=1, message="ok")
        return start, 3, True, "stub"

    monkeypatch.setattr(e.ik.phase4, "solve_active_set", stub)
    result = e.ik.continuous(np.zeros(3), lambda u: np.zeros(3))
    assert result["plane"] == "u1+u2" and result["iterations"] is None
    assert len(calls) == 12 and len(set(calls)) == 12
    assert result["completed_starts_nfev"] == 36
    for plane, start in calls:
        assert start[3-sum(plane)] == 0 and min(start) >= 0 and max(start) <= 10

    def fail(*args, **kwargs):
        raise ValueError("invalid point")

    monkeypatch.setattr(e.ik.phase4, "solve_active_set", fail)
    failed = e.ik.continuous(np.zeros(3), lambda u: np.zeros(3))
    rows = pd.DataFrame([result, failed])
    rows["method"] = "PCC"
    rows[e.TARGET] = 0.
    e.estimated(rows, lambda u: np.zeros_like(u))
    assert pd.isna(rows.estimated_error_mm.iloc[1])
    summary = e.metrics("B", rows)[0]
    assert summary["success_le_1mm"] == .5 and summary["failed"] == 1
    assert summary["attempted"] == 2 and summary["scored"] == 1


def test_command_projection_is_independent_of_responses(tmp_path, monkeypatch):
    from continuum_robot.phase7 import experiments as e, selection_inputs as inputs

    path = tmp_path / "candidates.csv"
    read = pd.read_csv

    def commands_only(file, **kwargs):
        assert kwargs["usecols"] == ["row_id", *e.p.INPUTS]
        return read(file, **kwargs)

    monkeypatch.setattr(inputs.pd, "read_csv", commands_only)

    class Fixed:
        def predict(self, commands, method):
            return commands

    def select(sign):
        frame = pd.DataFrame([[3, 10, 0, 0, sign, 0, 0], [8, 0, 10, 0, -sign, 0, 0]],
                             columns=["row_id", *e.p.INPUTS, *e.p.XYZ])
        frame.to_csv(path, index=False)
        raw = inputs.candidate_commands(path, [3, 8])
        candidates = raw[np.lexsort(raw.T[::-1])] / 10
        return e.select("A", np.array([[1., 0., 0.]]), Fixed(), candidates)

    original = select(1)
    assert (original.u1_mm == 1).all()
    pd.testing.assert_frame_equal(original, select(-1))


def test_select_a_never_enters_response_loader(monkeypatch):
    from continuum_robot.phase7 import __main__ as cli, experiments as e, selection_inputs as inputs
    targets = pd.DataFrame([[0, 7, 1., 2., 3.]], columns=["target_index", "target_id", *e.TARGET])
    monkeypatch.setattr("sys.argv", ["phase7", "select-a"])
    monkeypatch.setattr(inputs, "prepared_targets", lambda: (targets, [7], {}, {}))
    monkeypatch.setattr(inputs, "candidate_commands", lambda *_: np.array([[0, 1, 0]]))
    monkeypatch.setattr(cli.p, "checked_inputs", lambda: pytest.fail("Loaded candidate responses"))
    calls = []
    monkeypatch.setattr(e, "select_stage", lambda *args: calls.append(args))
    cli.main()
    assert len(calls) == 1 and calls[0][0] == "A"
    pd.testing.assert_frame_equal(calls[0][2], targets[e.TARGET])


def test_trf_initial_optimum_and_selected_start():
    from continuum_robot.phase7 import diagnostics as d
    target = np.array([2., 2., 0.])
    _, result, nit = d.tracked_start(target, lambda u: u, (0, 1), (2., 2.), d.phase4.IKConfig())
    assert nit == 0 and result.nfev == 1
    row = d.continuous(target, lambda u: u)
    assert row["iterations"] == 0 and row["selected_nfev"] == 1
    assert row["starts"] == 12 and row["completed_starts_nfev"] > 12


def test_trf_callback_counts_outer_iterations_only(monkeypatch):
    from types import SimpleNamespace
    from continuum_robot.phase7 import diagnostics as d
    starts = []

    def trf(fun, x0, *, callback, **kwargs):
        starts.append(tuple(x0))
        # Only the second start is an exact solution. Evaluation totals are deliberately different.
        n = 2 if len(starts) == 2 else 1
        for i in range(1, n + 1):
            callback(intermediate_result=SimpleNamespace(nit=i, nfev=3*i))
        return SimpleNamespace(x=x0, nfev=7, njev=3, status=1, success=True)

    monkeypatch.setattr(d.phase4, "least_squares", trf)
    row = d.continuous(np.array([8., 2., 0.]), lambda u: u)
    assert row["iterations"] == 2 and row["start_mm"] == "(8.0, 2.0)"
    assert row["selected_nfev"] == 7 and row["completed_starts_nfev"] == 84
    assert row["forward_calls"] == 12 and len(starts) == 12


def test_b_diagnostics_match_frozen_solver():
    from continuum_robot.phase7 import diagnostics as d
    target = np.array([3.5, 0., 4.25])
    old = d.ik.continuous(target, lambda u: u)
    new = d.continuous(target, lambda u: u)
    assert 0 < new["iterations"] < new["selected_nfev"]
    assert {k: v for k, v in old.items() if k != "iterations"} == {
        k: v for k, v in new.items() if k != "iterations"}


def test_pcc_verification_covers_both_variants():
    from continuum_robot.phase7 import pcc_checks
    rows = list(pcc_checks.rows())
    assert len(rows) == 6 and {r["geometry"] for r in rows} == {"A", "B"}
    assert all(r["tip_diff_mm"] <= 1e-12 and r["max_angle_diff_rad"] <= 1e-12 for r in rows)
