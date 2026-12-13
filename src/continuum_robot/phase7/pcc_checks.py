"""Six deterministic checks of the actual PCC functions; no models or dataset."""
import numpy as np
import pandas as pd

from . import protocol as p

FOLDER = p.OUT / "pcc_verification"
CASES = ((0, 0, 0), (10, 0, 0), (10, 10, 0))


def context():
    return dict(code=p.sources("kinematics/pcc_model.py", "phase7/pcc_checks.py"),
                L=p.pcc.L, d=p.pcc.d, cases=[list(u) for u in CASES])


def rows():
    for variant in ("A", "B"):
        for u in CASES:
            s = p.pcc.L if variant == "A" else p.pcc.L - np.mean(u)
            _, kappa, theta = p.pcc.pcc_phi_kappa_theta(*u, geometry=variant)
            x, y, z, angle = p.pcc.pcc_shape(*u, geometry=variant)
            forward = p.pcc.pcc_forward(*u, geometry=variant)
            tip = np.array([x[-1], y[-1], z[-1]])
            # Twice the angle of the chord to the initial tangent, independent of returned theta.
            arc = 2 * np.arctan2(np.hypot(*tip[:2]), tip[2])
            error = np.linalg.norm(tip - forward[:3])
            angular = max(abs(theta - a) for a in (kappa*s, arc, angle, forward[3]))
            if not any(u):
                np.testing.assert_allclose([x, y, z], [np.zeros_like(x), np.zeros_like(y),
                                           np.linspace(0, s, len(z))], atol=1e-12, rtol=0)
            p.require(angular <= 1e-12 and error <= 1e-12, f"PCC disagreement: {variant}, {u}")
            yield dict(geometry=variant, u_mm=str(u), s_mm=s, kappa_per_mm=kappa,
                       theta_rad=theta, arc_rad=arc, forward_xyz_mm=str(tuple(map(float, forward[:3]))),
                       shape_xyz_mm=str(tuple(map(float, tip))), max_angle_diff_rad=angular, tip_diff_mm=error)


def write():
    lineage = context()
    if not p.sealed(FOLDER, lineage):
        frame = pd.DataFrame(rows())
        FOLDER.mkdir(parents=True)
        frame.to_csv(FOLDER / "checks.csv", index=False)
        p.seal(FOLDER, lineage)
    print(FOLDER / "checks.csv")
    print((FOLDER / "checks.csv").read_text().strip())
