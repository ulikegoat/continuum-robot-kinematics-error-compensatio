# Phase 6 review v2: physical test results (A)

These results use original physical measurements, an assumed mm XYZ unit, and a PCC transform fitted on training measurements and selected on validation measurements. They do not identify the physical cable numbering or independently calibrate the sensor frame.

RQ1: Train-registered PCC RMSE = 6.320057 mm.
RQ2: FFNN RMSE = 0.369828 mm; compare against PCC on the same 4538 test rows.
RQ3: Linear 2.366183, Ridge2 1.543659, Ridge3 1.047735, KNN 0.321942, FFNN 0.369828 mm RMSE. A single static dataset and one split do not establish statistical significance.
RQ4: Sparse-grid test RMSE [mm]:

experiment method     N  RMSE_norm
  sparse_2    PCC 22625   6.291149
  sparse_2 Linear 22625   2.357853
  sparse_2 Ridge2 22625   1.510426
  sparse_2 Ridge3 22625   1.021691
  sparse_2    KNN 22625   0.409986
  sparse_2   FFNN 22625   0.537484
  sparse_5    PCC 29000   6.303842
  sparse_5 Linear 29000   2.364423
  sparse_5 Ridge2 29000   1.524752
  sparse_5 Ridge3 29000   1.036500
  sparse_5    KNN 29000   0.583183
  sparse_5   FFNN 29000   0.667176
 sparse_10    PCC 29925   6.319354
 sparse_10 Linear 29925   2.363751
 sparse_10 Ridge2 29925   1.533698
 sparse_10 Ridge3 29925   1.070729
 sparse_10    KNN 29925   0.883670
 sparse_10   FFNN 29925   0.980345

RQ5: Excluded-region test RMSE [mm]:

experiment method   N  RMSE_norm
  region_1    PCC 441   3.978304
  region_1 Linear 441   3.093167
  region_1 Ridge2 441   0.700781
  region_1 Ridge3 441   0.341817
  region_1    KNN 441   0.804666
  region_1   FFNN 441   0.161609
  region_2    PCC 441   5.278837
  region_2 Linear 441   1.621096
  region_2 Ridge2 441   1.053518
  region_2 Ridge3 441   0.839983
  region_2    KNN 441   0.755384
  region_2   FFNN 441   0.259796
  region_3    PCC 441   4.221619
  region_3 Linear 441   2.746286
  region_3 Ridge2 441   1.173807
  region_3 Ridge3 441   1.175323
  region_3    KNN 441   0.732602
  region_3   FFNN 441   0.229112

Limitations: no external coordinate/marker calibration, unknown measurement repeatability and history, one fixed split seed, no three-active-tendon observations, and no physical inverse-kinematics validation.
