# Phase 7: XYZ assumed millimetres; empirical frame, no independent calibration



Geometry: A

Targets SHA-256: 916778c65856ee1e218a27608897b6c9a8f7acf36c5ff71a5b64f4f75361c1ed



Geometry freeze SHA-256: 72fb88b1fddb43a3951113bc13d4deb938f732e4c27154fef47ec9978c9d4735

## PCC validation and verification

| geometry | assumption | registration | validation_RMSE_mm | N | legacy_tip_change_10_10_0_mm |
|---|---|---|---|---|---|
| A | constant centreline s=L | proper_rigid | 6.266874 | 4538 | 4.486725 |
| B | mean remaining tendon length s=L-mean(u) | proper_rigid | 7.030263 | 4538 | 6.664611 |

The chosen constant centreline is a modelling assumption, not a physical identification.

| geometry | u_mm | s_mm | kappa_per_mm | theta_rad | arc_rad | forward_xyz_mm | shape_xyz_mm | max_angle_diff_rad | tip_diff_mm |
|---|---|---|---|---|---|---|---|---|---|
| A | (0, 0, 0) | 110.000000 | 0.000000 | 0.000000 | 0.000000 | (0.000000, 0.000000, 110.000000) | (0.000000, 0.000000, 110.000000) | 0.00e+00 | 0.00e+00 |
| A | (10, 0, 0) | 110.000000 | 0.012121 | 1.333333 | 1.333333 | (0.000000, 63.092900, 80.184877) | (0.000000, 63.092900, 80.184877) | 0.00e+00 | 0.00e+00 |
| A | (10, 10, 0) | 110.000000 | 0.012121 | 1.333333 | 1.333333 | (-54.640054, 31.546450, 80.184877) | (-54.640054, 31.546450, 80.184877) | 0.00e+00 | 0.00e+00 |
| B | (0, 0, 0) | 110.000000 | 0.000000 | 0.000000 | 0.000000 | (0.000000, 0.000000, 110.000000) | (0.000000, 0.000000, 110.000000) | 0.00e+00 | 0.00e+00 |
| B | (10, 0, 0) | 106.666667 | 0.012500 | 1.333333 | 1.333333 | (0.000000, 61.180994, 77.755032) | (0.000000, 61.180994, 77.755032) | 2.22e-16 | 0.00e+00 |
| B | (10, 10, 0) | 103.333333 | 0.012903 | 1.333333 | 1.333333 | (-51.328536, 29.634544, 75.325187) | (-51.328536, 29.634544, 75.325187) | 2.22e-16 | 0.00e+00 |

Arc angle from the base-to-tip chord. Agreement checked to 1e-12 rad and 1e-12 mm.

## A. Recorded endpoint errors [mm]

| method | attempted | scored | mean_mm | median_mm | RMSE_mm | P95_mm | max_mm | success_le_1mm | exact_rate | zero_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| PCC | 500 | 500 | 4.346406 | 3.667712 | 5.350329 | 10.160261 | 14.685543 | 0.140000 | 0.096000 | 0.096000 |
| FFNN | 500 | 500 | 0.056440 | 0.000000 | 0.338011 | 0.000000 | 4.047687 | 0.976000 | 0.960000 | 0.960000 |
| KNN | 500 | 500 | 0.036893 | 0.000000 | 0.242166 | 0.000000 | 2.051797 | 0.984000 | 0.972000 | 0.972000 |



Paired changes (positive = improvement; equality within 1e-6 mm).

| method | improved | worsened | equal |
|---|---|---|---|
| FFNN | 448 | 4 | 48 |
| KNN | 452 | 0 | 48 |

Exact retrieval reuses a recording, not an independent trial.



No deterioration for KNN within the stated tolerance.



## S. Held-out direct XYZ prediction [mm]

| N | MAE_norm | RMSE_norm | Median_norm | P95_norm | MAX_norm | MAE_X | RMSE_X | MAX_abs_X | MAE_Y | RMSE_Y | MAX_abs_Y | MAE_Z | RMSE_Z | MAX_abs_Z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4538 | 0.173717 | 0.310423 | 0.113174 | 0.430522 | 2.963302 | 0.107999 | 0.208368 | 2.099276 | 0.073819 | 0.187948 | 1.793571 | 0.081474 | 0.132745 | 2.057601 |



## B. Surrogate-estimated errors [mm]

| method | attempted | scored | mean_mm | median_mm | RMSE_mm | P95_mm | max_mm | success_le_1mm | valid | converged | failed | boundary | convergence_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PCC | 500 | 500 | 4.341349 | 3.452853 | 5.264658 | 9.993181 | 14.393379 | 0.114000 | 500 | 500 | 0 | 105 | 1.000000 |
| FFNN | 500 | 500 | 0.206491 | 0.142110 | 0.321209 | 0.619937 | 2.217058 | 0.984000 | 500 | 500 | 0 | 3 | 1.000000 |



Estimated RMSE(PCC) minus RMSE(FFNN): 4.943449 mm. The absolute gap is larger than the test RMSE of S (0.310423 mm). These RMSEs can cover different successful subsets.

S introduces uncertainty. Its aggregate RMSE is not a bound for an individual command. Continuous IK has not been measured on the robot.

Error statistics use scored cases. Rates use all 500 attempts; boundary counts use valid returns.

[B v2 per-target results](experiment_b_v2/evaluation/results.csv) | [Comparison to archived B](experiment_b_v2/comparison/comparison.json)

Selected start: completed outer TRF iterations (callback nit); initial point is iteration 0. Range: 5 to 27 in 1000 selected runs. max_nfev=120 is a per-start function-evaluation budget, not an iteration cap.

The B plots are the archived control plots, retained after numerical agreement was checked.



![a_cdf_v2](../../../figures/publication/phase7/a_cdf_v2.png)



![a_ffnn_deterioration](../../../figures/publication/phase7/a_ffnn_deterioration.png)



![a_ffnn_improvement_v2](../../../figures/publication/phase7/a_ffnn_improvement_v2.png)



![a_knn_improvement_v2](../../../figures/publication/phase7/a_knn_improvement_v2.png)



![a_paired](../../../figures/publication/phase7/a_paired.png)



![b_by_target](../../../figures/publication/phase7/b_by_target.png)



![b_cdf](../../../figures/publication/phase7/b_cdf.png)
