# Phase 7: XYZ assumed millimetres; empirical frame, no independent calibration



Geometry: A

Targets SHA-256: 916778c65856ee1e218a27608897b6c9a8f7acf36c5ff71a5b64f4f75361c1ed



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



![a_cdf](../../../figures/publication/phase7/a_cdf.png)



![a_ffnn_deterioration](../../../figures/publication/phase7/a_ffnn_deterioration.png)



![a_ffnn_improvement](../../../figures/publication/phase7/a_ffnn_improvement.png)



![a_knn_improvement](../../../figures/publication/phase7/a_knn_improvement.png)



![a_paired](../../../figures/publication/phase7/a_paired.png)



![b_by_target](../../../figures/publication/phase7/b_by_target.png)



![b_cdf](../../../figures/publication/phase7/b_cdf.png)
