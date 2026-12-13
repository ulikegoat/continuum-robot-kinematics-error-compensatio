# Phase 7. Compensated inverse kinematics

**Decision: geometry A.** The [frozen record](../artifacts/phase7/geometry/geometry.json) precedes corrected test scoring. The [final report](../results/final/phase7/report_v2.md) and [results and reproduction commands](../README.md#7-compensated-inverse-kinematics) distinguish static forward errors, discrete recorded responses and surrogate estimates. The [original report](../results/final/phase7/report.md) remains the control for B v2.

## Geometry

Let $u_i=a_i/10$ and $l_i=L-u_i$. With equally spaced tendons on a circular section, a constant-curvature path has differential lengths $l_i-\bar l=-d\theta\cos(\phi-\alpha_i)$ in a suitable angular convention. The three cosines sum to zero and their squared sum is $3/2$. Consequently

$$
D=\tfrac12\sum_{i<j}(l_i-l_j)^2=\tfrac32\sum_i(l_i-\bar l)^2
=\tfrac94 d^2\theta^2,\qquad \theta=\frac{2\sqrt D}{3d},\qquad \kappa=\frac{\theta}{s}.
$$

Differences determine bend, not absolute centreline length. The existing axes and tendon order give $\phi=\operatorname{atan2}(\sqrt3(l_2+l_3-2l_1),3(l_2-l_3))$. At zero bend the plane is immaterial. The implementation uses differences of shortenings to avoid subtracting nearly equal squared lengths. At arc fraction $t$ the radial and axial coordinates are $(1-\cos(t\theta))/\kappa$ and $\sin(t\theta)/\kappa$; rotate the radial coordinate by $\phi$. Equivalent sinc expressions give a continuous straight limit $(0,0,ts)$.

* A: $s=L$. Assume an inextensible centreline. Use the differential command only; mean take-up need not represent shortening of the backbone. The three input lengths cannot all be exact in-segment paths under this assumption when their mean differs from L.
* B: $s=\bar l=L-\bar u$. Assume the remaining lengths represent in-segment paths, so the common mode shortens the centreline. This preserves the old curvature, but changes the integrated length.

The historical implementation paired $\theta=\kappa\bar l$ with an arc through $\kappa L$. For (10,10,0) these are about 1.333 and 1.419 rad. Both A and B change Cartesian predictions. The comparison includes a non-parity probe and stops on unexpected parity. [PCC](../src/continuum_robot/kinematics/pcc_model.py) retains the legacy default for Phases 1–6; corrected paths explicitly name A or B. Historical synthetic datasets, Phase 3 weights and Phase 4 benchmarks are not recalculated. The web and desktop viewers retain historical curves and matching models only. They report the displayed arc angle (zero for the guarded straight branch), not the legacy nominal angle. The loader rejects corrected metadata in historical mode. No measured backbone or corrected GUI benchmark is implied.

### Validation and implementation checks

| Variant | Centreline | Validation N | Registered RMSE [assumed mm] |
|---|---|---:|---:|
| A (selected) | Nominal length | 4538 | 6.266874 |
| B | Mean remaining length | 4538 | 7.030263 |

Both use proper rigid registration, permutation [0,2,1] and the same archived split. The [comparison](../results/final/phase7/validation/comparison.csv) supports A over B, not physical identification of the backbone. On the random test, [historical PCC](../results/final/phase6_review_v2/all_metrics.csv) scored 4.970205 mm, [corrected A](../results/final/phase6_geometry_corrected/A/all_metrics.csv) 6.320057 mm. The historical arc magnified the nominal bend by the ratio of nominal to mean remaining length. This could have partially absorbed unmodelled mechanical errors. Removing the inconsistency need not improve fit to measurements. Neither test RMSE selected the geometry.

The `pcc-checks` stage evaluates both variants at (0,0,0), (10,0,0), (10,10,0) mm. Its sealed `pcc_verification/checks.csv` contains centreline length, curvature, returned angle, arc angle independently recovered as twice the base-to-tip chord angle to the initial tangent, both endpoint vectors, maximum angular discrepancy and endpoint distance. It checks the entire straight curve at zero. Tolerances: 1e-12 rad and 1e-12 mm. The submission report embeds these computed results; no measured XYZ or trained model enters this check.

## Parameter provenance

| Quantity | Value or convention | Evidence and status |
|---|---|---|
| Length L | 110 mm | PCC code, confirmed nominal constant; no independent length calibration |
| Routing d | 5 mm | PCC code, nominal routing assumption |
| Actuator a | integer 0–100 | [Raw file](../data/real/Dataset-Actions-Positions.txt), recorded command units, not mm |
| Shortening u | a/10 mm, up to two active | Phase 6 protocol conversion, not independently calibrated |
| XYZ | assumed mm, scale 1 | [Physical data notes](physical_validation.md); unconfirmed units |
| Sensor axes and origin | unknown | No external transform supplied |
| Tracked marker | treated as tip | Unknown marker location/offset; no shape observations |
| Registration | row vector: local PCC with permuted tendons times R plus translation | [Review v2](../src/continuum_robot/phase5/review_v2.py), empirical, no scale fitting |

Train rows alone determine translations and proper or reflected orthogonal fits for each permutation. Validation RMSE selects the transform using the existing v2 tie rule. The permutation is not a physical identification. Compare A and B on the same random validation rows, prefer the lower registered baseline RMSE unless construction evidence warrants a different choice, and record the reason. No test score or residual fit selects the geometry. The freeze binds the comparison, assumptions, source, code, flagged data and split hashes; it cannot be replaced by a later CLI choice.

The [random index file](../results/final/phase5_real_compensation/splits/random.json) has archived byte SHA-256 `faa7e5488d4ff258783f28646136ed92ff6a8f096932a19ae9c101765c305e2a`. The loader checks the archive, exact raw/processed row agreement, uniqueness, complete disjoint partitions and 21,174/4,538/4,538 sizes. Quality checks require exactly the missing origin and the 50 missing raw commands (k,2k,0), k=1…50. Their cause is unknown. Nothing is imputed. Original local-jump flags are descriptive only. Full random-test results remain primary; historical and corrected all/flagged/unflagged RMSE and counts are separate. Historical QA is not a geometry-selection input.

## Integrity and compatibility

[Shared policy](../src/continuum_robot/common/integrity.py) `sha256-lf-v1` maps CRLF and bare CR to LF for explicitly listed text suffixes before hashing bytes. No whitespace trimming, decoding, number conversion or CSV rewriting occurs. All other suffixes, including joblib and PyTorch files, are byte-exact. Untagged historical digests must match original bytes or one uniform LF/CRLF rendering against the stored trusted value. Unknown policies fail. Existing provenance is never replaced to accommodate a mismatch. Hashes detect drift relative to trusted metadata, not malicious replacement of an entire archive.

The corrected review repeats random, sparse 0.2/0.5/1.0 mm and three excluded regions, using each archived partition, train-only scalers and registration, fresh residual targets, all six methods, the original validation search, seed 42 and 300-epoch cap. Results and artifacts use `phase6_geometry_corrected/<A or B>/` under `results/final/` and `artifacts/`. Registration, weights, scalers, model metadata, fit/selection/test IDs and freeze must match before use. Completed compatible protocols are reused. Partial or incompatible folders stop the workflow; inspect and archive them separately before a deliberate rebuild. Never edit expected hashes. Keep the environment fixed through scoring. Figure style and report code are outside the training freeze.

### Scope of the corrected protocols

Each corrected fit uses its own training rows; however, all seven protocols inherit A. The following counts are intersections of the [archived test ID sets](../results/final/phase5_real_compensation/splits/) with the random training and validation rows used to fit and select the geometry registration.

| Test | N | Also random train | Also random validation |
|---|---:|---:|---:|
| Random | 4538 | 0 | 0 |
| Sparse 0.2 / 0.5 / 1.0 mm | 22625 / 29000 / 29925 | 15807 / 20283 / 20934 | 3371 / 4353 / 4489 |
| Region 1 / 2 / 3 | 441 each | 307 / 307 / 310 | 69 / 66 / 73 |

Additional protocol scores compare methods **conditional on the shared choice of A**. They are not fully independent tests of geometry selection. KNN had the lowest spatial RMSE on random and sparse grids; FFNN had the lowest on the three internal holes (two active coordinates from 4 to 6 mm). These holes do not test extrapolation beyond 10 mm. Neither those fits nor their scores feed the two primary IK experiments: both use only random-split artifacts and the random test population, disjoint from the random geometry fit and validation rows.

## Fixed targets and evidence

Use NumPy default_rng(42).choice on the saved test ID sequence, size 500 without replacement, preserving order. The target CSV has only order, ID and XYZ. The outer driver manages provenance; the selector receives anonymous XYZ, model predictions or a forward callable, never target commands, row IDs, response tables or S. Per-method commands are sealed before scoring. The separate scoring stage joins IDs and references. All XYZ errors are Euclidean distances in **assumed mm**. Spatial RMSE is the square root of the mean squared distances, not an average of axis RMSEs.

**A: recorded response.** Precompute registered PCC and matched FFNN/KNN residual-corrected predictions over all 4,538 test commands. Take the nearest prediction, first in lexicographic command order on exact ties. The distance to the chosen prediction differs from the distance to the corresponding recorded response. The target's own command is available, so exact-ID and error ≤ 1e-9 mm rates are reported separately and do not test repeatability. Paired changes are recorded PCC error minus recorded corrected error; absolute changes ≤ 1e-6 mm are equal. Example plots use the greatest improvement and deterioration per model, first target on ties. Missing directions are reported, not manufactured. All A rates and statistics use 500 cases per model.

The selection CLI now verifies full-file digests but reads only row ID and command columns from the candidate CSV. The IDs index the archived split and are removed before the search. Target XYZ come from the sealed target file. Scoring loads the measured table, verifies the targets against their original rows, and joins commands to responses. Changing any source bytes outside the hash policy still invalidates the run. The archived [paired counts](../results/final/phase7/experiment_a/evaluation/paired.csv) are 448/4/48 for FFNN and 452/0/48 for KNN (improved/worse/equal); recorded RMSE fell from 5.350329 to 0.338011 and 0.242166 mm respectively.

**Independent evaluator S.** Local linear radial basis interpolation (degree-zero polynomial, viable on coplanar neighbourhoods) fits absolute XYZ to training commands in common mm units, without PCC, residuals or fitted scaling. A small validation search compares 12/32 neighbours and smoothing 0/0.02. Local solves avoid a dense global kernel matrix. Lowest spatial validation RMSE wins, then fewer neighbours and less smoothing. S was frozen without refitting on validation. The selected 32 neighbours and zero smoothing gave 0.302768 mm validation RMSE. On 4,538 test rows the RMSE was 0.310423 mm, P95 0.430522 mm, XYZ RMSE 0.208368 / 0.187948 / 0.132745 mm. Independence concerns the prediction function, not the training population.

**B: surrogate estimate.** The [Phase 4 solver](../src/continuum_robot/phase4/inverse_kinematics.py) runs bounded SciPy least squares on planes (1,2), (1,3), (2,3) with starts (2,2), (8,2), (2,8), (8,8) mm each. Both forward models use bounds 0–10, 120 reported evaluations per start, tolerances 1e-10 and the same bound-aware numerical Jacobian (step 1e-4 times max(1, absolute coordinate), avoiding float32 cancellation). Choose the least predicted distance among finite feasible returns, first plane/start on exact ties. A nonconverged winner stays a failure. No successful substitute is chosen post hoc. Boundary means either free coordinate within 1e-6 mm of either bound; the fixed zero does not count.

Each method has 500 attempts including failures. Valid counts include finite feasible nonconverged returns. Boundary counts concern valid returns. Only valid converged solutions receive S estimates and contribute to error summaries. Failure count is attempts minus scored. Convergence and ≤1 mm success fractions divide by all attempts. The B cumulative plot likewise divides by all attempts. In the archived run both methods converged on 500/500; estimated RMSE was 5.264658 vs 0.321209 mm (gap 4.943449 mm). S can err differently across commands; its test RMSE is neither a pointwise upper bound nor a significance threshold. No new physical execution, repeatability or continuous IK accuracy is established.

### Diagnostic revision of B

The original `experiment_b/` had empty iteration fields. [B v2](../src/continuum_robot/phase7/diagnostics.py) retains the frozen planes, starts, bounds, Jacobian, objective, stopping tolerances and first-minimum rule. SciPy 1.17.1 calls `callback(intermediate_result)` after each completed outer TRF iteration, including one ending without an accepted step. The stored `iterations` is the winning start's final sequential `nit`, zero for convergence at the initial point, absent only without a valid return. Inner trial evaluations are not outer iterations. The callback never changes the iterate or requests termination.

`max_nfev=120` is the **per-start residual evaluation budget**, not an iteration cap. `selected_nfev` and `completed_starts_nfev` are SciPy evaluation counts, not Jacobian counts or iteration counts. `forward_calls` additionally counts explicit finite differences and final distance checks. No count is inferred from these other diagnostics.

Both control plans remain tied to their original source hashes. The v2 settings additionally bind the new entry point, isolated loader and diagnostic solver before selection. Scoring binds the selection and S manifests. Comparison matches ordered target index, ID and method, checks identical target XYZ and requires 1,000 populated iteration counts. The absolute tolerance for commands, predicted distances, estimated errors and metric values in mm is 1e-6 (zero relative tolerance); counts, rates, selected planes/starts and diagnostic statuses must agree exactly. A failed comparison blocks the v2 report. Preserve the evidence and investigate; do not edit trusted hashes.

**[Equivalence confirmed](../results/final/phase7/experiment_b_v2/comparison/comparison.json)** (`equivalent: true`). The [final B v2 CSV](../results/final/phase7/experiment_b_v2/evaluation/results.csv) contains iteration counts for 1,000/1,000 selected runs (5–27 outer TRF iterations). Maximum absolute differences in commands, predicted distances, estimated errors and every reported metric were zero. No selected start, plane, status or boundary flag changed.

## Environment and submission workflow

The local Windows environment for the corrected results is CPython 3.11.9, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2, scikit-learn 1.9.1, joblib 1.6.0, PyTorch 2.15.0 (CPU), Matplotlib 3.11.2 and pytest 9.2.0. These are observed versions, not pins in `requirements.txt`. Historical Phase 3 scalers and Phase 6 review-v2 sklearn artifacts were serialized with 1.8.0. Loading those in 1.9.1 can issue compatibility warnings; do not infer numerical equivalence or silently resave them. Use a matching historical environment for exact historical reproduction. The corrected physical models use 1.9.1.

The supplied full-suite output for `& $py -m pytest -q -ra` confirms **41 passed, 7 warnings in 34.98s**:

| Count | Warning | Source |
|---:|---|---|
| 1 | StarletteDeprecationWarning | FastAPI TestClient imports Starlette's deprecated `httpx` integration. |
| 3 | InconsistentVersionWarning | API tests loaded two historical StandardScaler instances and one KNeighborsRegressor saved with scikit-learn 1.8.0 under 1.9.1. |
| 3 | Pandas4Warning | Deprecated `DataFrame.set_index(verify_integrity=True)`: once in `experiments.py`, twice in `selection_inputs.py`. |

The following commands reproduce the completed submission workflow. Stop on any error. Only `select-b-v2` performs a search on a cache miss; no model training is required.

```powershell
$py = '.\.venv-clean\Scripts\python.exe'
& $py -m pytest -q -ra
& $py -m continuum_robot.phase7 pcc-checks
& $py -m continuum_robot.phase7 select-b-v2
& $py -m continuum_robot.phase7 score-b-v2
& $py -m continuum_robot.phase7 compare-b
& $py scripts/regenerate_publication_figures.py --phase 7 --only 7/a_cdf_v2 7/a_ffnn_improvement_v2 7/a_knn_improvement_v2
& $py -m continuum_robot.phase7 report-v2
```

The [final report](../results/final/phase7/report_v2.md) includes the [six PCC checks](../results/final/phase7/pcc_verification/checks.csv) and revised figures: [CDF](../figures/publication/phase7/a_cdf_v2.png), [FFNN improvement](../figures/publication/phase7/a_ffnn_improvement_v2.png) and [KNN improvement](../figures/publication/phase7/a_knn_improvement_v2.png). B v2 supersedes the original B CSV for submission. For a numbered re-score of the same selected commands use `score-b-v2 --repeat 1`.

### Version identification

Before committing, review `git status --short --untracked-files=all` and `git diff --check`. Include the previously untracked Phase 7 code, tests, documentation, corrected Phase 6 artifacts and outputs, Phase 7 geometry/S, selections, results and figures. Inspect `git diff --cached --stat` and `git diff --cached --check` after staging only intended files. Commit manually. Then run:

```powershell
git rev-parse HEAD
git status --porcelain
git ls-tree -r --name-only HEAD -- src/continuum_robot/phase7 tests/test_phase7.py artifacts/phase7 artifacts/phase6_geometry_corrected results/final/phase6_geometry_corrected results/final/phase7 figures/publication/phase7
```

Confirm a clean status and complete tree. Use the full returned commit SHA in the submitted thesis and handover note, together with the test summary, geometry freeze and target digests in the report. Do not place a guessed self-referential commit ID in a tracked file. Push manually and verify that the submitted remote revision contains this SHA.

## Original workflow for a separate rebuild

PowerShell from the repository root, using the existing clean environment:

```powershell
$py = '.\.venv-clean\Scripts\python.exe'
& $py -m pytest -q tests/test_phase7.py tests/test_phase6_review_v2.py
& $py -m continuum_robot.phase7 quality
& $py -m continuum_robot.phase7 compare
```

Stop on any error. Review `results/final/phase7/validation/comparison.csv` **before** continuing. The submitted choice is A. This is a reconstruction procedure, not a way to change the existing decision.

```powershell
$variant = 'A'
$reason = Read-Host 'Construction and validation rationale'
& $py -m continuum_robot.phase7 freeze --variant $variant --rationale $reason
& $py -m continuum_robot.phase7 rebuild
& $py -m continuum_robot.phase7 targets
& $py -m continuum_robot.phase7 select-a
& $py -m continuum_robot.phase7 score-a
& $py -m continuum_robot.phase7 train-s
& $py -m continuum_robot.phase7 test-s
& $py -m continuum_robot.phase7 smoke
& $py -m continuum_robot.phase7 select-b
& $py -m continuum_robot.phase7 score-b
& $py scripts/regenerate_publication_figures.py --phase 7
& $py -m continuum_robot.phase7 report
```

Only `rebuild` and `train-s` train compensation models and S. Smoke uses three targets and separate `smoke/` outputs; it is optional. Do not tune from test cases. The two selection stages are separate from scoring. To recompute scores without refitting or optimizing, append `--repeat 1` to a score command for a new numbered directory. Compatible sealed stages are reused. Full plotting and `report` are for a separate control reconstruction only; the submission workflow above preserves the archived files.

Under `results/final/phase7/`, inspect `quality/`, `validation/`, `targets/`, `surrogate/metrics.csv`, and `experiment_a/` and `experiment_b/` (selection/commands.csv; evaluation/results.csv, metrics.csv, summary.json; A also paired.csv and examples.csv). Expect 1,500 and 1,000 final rows, respectively. Frozen geometry and S are under `artifacts/phase7/`; PNG/SVG/PDF figures are under `figures/publication/phase7/`. The generated `report.md` references available plots and keeps the evidence sources separate.
