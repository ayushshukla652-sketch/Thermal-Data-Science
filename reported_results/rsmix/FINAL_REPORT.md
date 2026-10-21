# RSMix - final results

Generated 2026-10-19 20:50. Test N-RMSE = mean of daily RMSE over the test days (Kula: 53 days; Melbourne: last 30% of days, normalised by the pre-validation sigma). Lower is better. All our models use default settings unless marked 'tuned'.


## Key findings (auto-generated)

- K1_benchmark S1: 7 days, basic: RSMix 0.1088 = -17.6% vs paper best, +7.3% vs our tuned best.
- K1_benchmark S2: 7 days, + calendar: RSMix 0.1148 = -13.0% vs paper best, +10.7% vs our tuned best.
- K1_benchmark S3: 1 day, + calendar: RSMix 0.1114 = -12.3% vs paper best, +4.7% vs our tuned best.
- K2_realistic S1: 7 days, basic: RSMix 0.1195 = -9.4% vs paper best, +17.9% vs our tuned best.
- K2_realistic S2: 7 days, + calendar: RSMix 0.1151 = -12.8% vs paper best, +10.9% vs our tuned best.
- K2_realistic S3: 1 day, + calendar: RSMix 0.1196 = -5.8% vs paper best, +12.5% vs our tuned best.
- Tuning: mean default 0.1120 vs tuned 0.1106.
- D1 S1: 7 days, basic: best model RSMix-noPRS 0.1257 (earlier tuned RF 0.1275).
- D1 S2: 7 days, + calendar: best model PRS-only 0.1244 (earlier tuned RF/XGB 0.1273).
- D1 S3: 1 day, + calendar: best model PRS-only 0.1261 (earlier tuned XGBoost 0.1259).
- D2 S1: 7 days, basic: best model RLinear 0.1959 (earlier tuned RF 0.2002).
- D2 S2: 7 days, + calendar: best model RLinear 0.1959 (earlier tuned RF 0.2014).
- D2 S3: 1 day, + calendar: best model RSMix-noPRS 0.1939 (earlier tuned RF 0.2003).


## Kula, benchmark setting (forecast-day drivers known, as in the paper)

Paper best: S1 0.132, S2 0.132, S3 0.127. Our earlier Optuna-tuned best: S1 0.1014 (TSMixer), S2 0.1037 (XGBoost), S3 0.1064 (XGBoost).

```
              Scenario         Model  Test N-RMSE  SD (seeds)  vs paper %  vs tuned best %  RSMix-uniform vs this: paired p RSMix wins (days)  Params
     S1: 7 days, basic       RSMix-F       0.1082      0.0004       -18.0              6.8                           0.0006             18/53  148229
     S1: 7 days, basic       RSMix-H       0.1085      0.0008       -17.8              7.0                           0.7342             22/53  148805
     S1: 7 days, basic RSMix-uniform       0.1088      0.0005       -17.6              7.3                              NaN                    148229
     S1: 7 days, basic         RSMix       0.1123      0.0025       -14.9             10.7                           0.0186             34/53  148229
     S1: 7 days, basic      PRS-only       0.1153      0.0013       -12.7             13.7                           0.0151             31/53    9983
     S1: 7 days, basic       RLinear       0.1207      0.0006        -8.6             19.0                           0.0009             42/53   64608
     S1: 7 days, basic   RSMix-noPRS       0.1224      0.0028        -7.2             20.8                           0.0005             39/53  138213
     S1: 7 days, basic       DLinear       0.1270      0.0025        -3.8             25.3                           0.0000             40/53  129216
     S1: 7 days, basic  Fourier-only       0.1568      0.0000        18.8             54.7                           0.0000             45/53     384
     S1: 7 days, basic SeasonalNaive       0.1757      0.0000        33.1             73.3                           0.0000             51/53       0
S2: 7 days, + calendar       RSMix-H       0.1107      0.0007       -16.2              6.7                           0.0380             23/53  149290
S2: 7 days, + calendar       RSMix-F       0.1138      0.0036       -13.8              9.7                           0.0000             11/53  148714
S2: 7 days, + calendar RSMix-uniform       0.1148      0.0036       -13.0             10.7                              NaN                    148714
S2: 7 days, + calendar         RSMix       0.1185      0.0040       -10.2             14.3                           0.0232             28/53  148714
S2: 7 days, + calendar       RLinear       0.1207      0.0006        -8.6             16.4                           0.2373             32/53   64608
S2: 7 days, + calendar   RSMix-noPRS       0.1224      0.0028        -7.2             18.1                           0.1311             27/53  138213
S2: 7 days, + calendar      PRS-only       0.1239      0.0028        -6.1             19.5                           0.0065             32/53   10468
S2: 7 days, + calendar       DLinear       0.1270      0.0025        -3.8             22.5                           0.0124             34/53  129216
S2: 7 days, + calendar  Fourier-only       0.1568      0.0000        18.8             51.2                           0.0000             43/53     384
S2: 7 days, + calendar SeasonalNaive       0.1757      0.0000        33.1             69.5                           0.0000             50/53       0
 S3: 1 day, + calendar       RSMix-H       0.1090      0.0005       -14.1              2.5                           0.1725             25/53   28807
 S3: 1 day, + calendar       RSMix-F       0.1104      0.0015       -13.1              3.8                           0.0124             19/53   28519
 S3: 1 day, + calendar RSMix-uniform       0.1114      0.0020       -12.3              4.7                              NaN                     28519
 S3: 1 day, + calendar         RSMix       0.1133      0.0033       -10.8              6.5                           0.0167             31/53   28519
 S3: 1 day, + calendar      PRS-only       0.1169      0.0026        -8.0              9.8                           0.0454             33/53   10468
 S3: 1 day, + calendar       RLinear       0.1219      0.0002        -4.0             14.5                           0.0393             33/53    9312
 S3: 1 day, + calendar   RSMix-noPRS       0.1223      0.0004        -3.7             14.9                           0.0325             33/53   18018
 S3: 1 day, + calendar       DLinear       0.1252      0.0016        -1.4             17.6                           0.0365             28/53   18624
 S3: 1 day, + calendar  Fourier-only       0.1597      0.0000        25.7             50.1                           0.0000             48/53     384
 S3: 1 day, + calendar SeasonalNaive       0.1757      0.0000        38.4             65.2                           0.0000             50/53       0
```

## Kula, realistic setting (drivers known only up to midnight)

Paper best: S1 0.132, S2 0.132, S3 0.127. Our earlier Optuna-tuned best: S1 0.1014 (TSMixer), S2 0.1037 (XGBoost), S3 0.1064 (XGBoost).

```
              Scenario         Model  Test N-RMSE  SD (seeds)  vs paper %  vs tuned best %  RSMix-uniform vs this: paired p RSMix wins (days)  Params
     S1: 7 days, basic       RSMix-H       0.1185      0.0013       -10.2             16.9                           0.1551             22/53  148805
     S1: 7 days, basic       RSMix-F       0.1190      0.0007        -9.8             17.4                           0.0396             24/53  148229
     S1: 7 days, basic RSMix-uniform       0.1195      0.0007        -9.4             17.9                              NaN                    148229
     S1: 7 days, basic       RLinear       0.1207      0.0006        -8.6             19.0                           0.7545             32/53   64608
     S1: 7 days, basic   RSMix-noPRS       0.1224      0.0028        -7.2             20.8                           0.4543             29/53  138213
     S1: 7 days, basic         RSMix       0.1238      0.0022        -6.2             22.1                           0.0731             28/53  148229
     S1: 7 days, basic       DLinear       0.1270      0.0025        -3.8             25.3                           0.0501             35/53  129216
     S1: 7 days, basic      PRS-only       0.1379      0.0008         4.4             36.0                           0.0000             39/53    9983
     S1: 7 days, basic  Fourier-only       0.1568      0.0000        18.8             54.7                           0.0000             44/53     384
     S1: 7 days, basic SeasonalNaive       0.1757      0.0000        33.1             73.3                           0.0000             51/53       0
S2: 7 days, + calendar       RSMix-F       0.1145      0.0005       -13.2             10.4                           0.0440             22/53  148714
S2: 7 days, + calendar RSMix-uniform       0.1151      0.0008       -12.8             10.9                              NaN                    148714
S2: 7 days, + calendar       RSMix-H       0.1157      0.0007       -12.4             11.5                           0.5773             33/53  149290
S2: 7 days, + calendar         RSMix       0.1199      0.0022        -9.2             15.6                           0.0170             37/53  148714
S2: 7 days, + calendar       RLinear       0.1207      0.0006        -8.6             16.4                           0.1268             32/53   64608
S2: 7 days, + calendar   RSMix-noPRS       0.1224      0.0028        -7.2             18.1                           0.0500             35/53  138213
S2: 7 days, + calendar       DLinear       0.1270      0.0025        -3.8             22.5                           0.0012             36/53  129216
S2: 7 days, + calendar      PRS-only       0.1405      0.0018         6.4             35.5                           0.0000             47/53   10468
S2: 7 days, + calendar  Fourier-only       0.1568      0.0000        18.8             51.2                           0.0000             46/53     384
S2: 7 days, + calendar SeasonalNaive       0.1757      0.0000        33.1             69.5                           0.0000             51/53       0
 S3: 1 day, + calendar       RSMix-H       0.1181      0.0003        -7.0             11.0                           0.1073             19/53   28807
 S3: 1 day, + calendar RSMix-uniform       0.1196      0.0007        -5.8             12.5                              NaN                     28519
 S3: 1 day, + calendar       RSMix-F       0.1198      0.0008        -5.7             12.6                           0.6448             33/53   28519
 S3: 1 day, + calendar         RSMix       0.1199      0.0008        -5.6             12.7                           0.8151             24/53   28519
 S3: 1 day, + calendar       RLinear       0.1219      0.0002        -4.0             14.5                           0.5241             28/53    9312
 S3: 1 day, + calendar   RSMix-noPRS       0.1223      0.0004        -3.7             14.9                           0.4199             27/53   18018
 S3: 1 day, + calendar       DLinear       0.1252      0.0016        -1.4             17.6                           0.3147             27/53   18624
 S3: 1 day, + calendar      PRS-only       0.1364      0.0022         7.4             28.2                           0.0000             41/53   10468
 S3: 1 day, + calendar  Fourier-only       0.1597      0.0000        25.7             50.1                           0.0000             48/53     384
 S3: 1 day, + calendar SeasonalNaive       0.1757      0.0000        38.4             65.2                           0.0000             52/53       0
```

## Kula, fast variant (tanh activation, max 15 epochs)

```
              Scenario                       Model  Test N-RMSE  Default-settings N-RMSE  Change %  Seconds per run
     S1: 7 days, basic       RSMix-H (tanh, 15 ep)       0.1085                   0.1085       0.0             66.3
     S1: 7 days, basic RSMix-uniform (tanh, 15 ep)       0.1078                   0.1088      -0.9             66.7
S2: 7 days, + calendar       RSMix-H (tanh, 15 ep)       0.1107                   0.1107       0.0             64.8
S2: 7 days, + calendar RSMix-uniform (tanh, 15 ep)       0.1115                   0.1148      -2.9             67.4
 S3: 1 day, + calendar       RSMix-H (tanh, 15 ep)       0.1090                   0.1090      -0.0             67.0
 S3: 1 day, + calendar RSMix-uniform (tanh, 15 ep)       0.1079                   0.1114      -3.2             64.3
```

## Robustness of the settings: 200-trial robust tuning vs defaults

Selection on validation only: early stopping on the 7 days before validation, trials scored by walking through the 14 validation days with daily retraining, 2 seeds per trial.

```
              Scenario  Default  Robust-tuned (200 trials)  Tuned vs default %  p (tuned vs default)  Tuned without physics  p (physics, tuned)
     S1: 7 days, basic   0.1089                     0.1077                -1.1                0.4126                 0.1228              0.0002
S2: 7 days, + calendar   0.1167                     0.1112                -4.8                0.0374                 0.1242              0.0025
 S3: 1 day, + calendar   0.1103                     0.1129                 2.3                0.1734                 0.1239              0.0402
```

## Sensitivity (validation-only curves, one setting at a time)

See selection_curves_s1/2/3.png and learning_curve_s*.png; chosen settings in selected_s*.json.

```
 scenario             model   test     sd
        1 RSMix-noPRS-tuned 0.1227 0.0018
        1       RSMix-tuned 0.1078 0.0005
        1     RSMix-uniform 0.1088 0.0005
        2 RSMix-noPRS-tuned 0.1200 0.0011
        2       RSMix-tuned 0.1116 0.0023
        2     RSMix-uniform 0.1148 0.0036
        3 RSMix-noPRS-tuned 0.1221 0.0003
        3       RSMix-tuned 0.1110 0.0018
        3     RSMix-uniform 0.1114 0.0020
```

## Melbourne D1: server inlet air (76 servers, realistic)

```
              Scenario         Model  Test N-RMSE     SD  MAE (deg C)  vs earlier tuned RF (0.1275) %  RSMix-uniform vs this: paired p  Params  vs earlier tuned RF/XGB (0.1273) %  vs earlier tuned XGBoost (0.1259) %
     S1: 7 days, basic   RSMix-noPRS       0.1257 0.0003        0.229                            -1.4                           0.4030  302853                                 NaN                                  NaN
     S1: 7 days, basic      PRS-only       0.1261 0.0002        0.227                            -1.1                           0.6789   13927                                 NaN                                  NaN
     S1: 7 days, basic RSMix-uniform       0.1266 0.0002        0.230                            -0.7                              NaN  316813                                 NaN                                  NaN
     S1: 7 days, basic       RSMix-F       0.1267 0.0004        0.230                            -0.6                           0.4883  316813                                 NaN                                  NaN
     S1: 7 days, basic       RSMix-H       0.1273 0.0003        0.230                            -0.1                           0.2681  317677                                 NaN                                  NaN
     S1: 7 days, basic       RLinear       0.1275 0.0004        0.230                            -0.0                           0.0515  145296                                 NaN                                  NaN
     S1: 7 days, basic       DLinear       0.1447 0.0008        0.284                            13.5                           0.0000  290592                                 NaN                                  NaN
     S1: 7 days, basic SeasonalNaive       0.1793 0.0000        0.309                            40.6                           0.0000       0                                 NaN                                  NaN
S2: 7 days, + calendar      PRS-only       0.1244 0.0003        0.231                             NaN                           0.1893   14412                                -2.3                                  NaN
S2: 7 days, + calendar   RSMix-noPRS       0.1257 0.0003        0.229                             NaN                           0.6282  302853                                -1.3                                  NaN
S2: 7 days, + calendar       RSMix-F       0.1260 0.0015        0.233                             NaN                           0.1557  317298                                -1.0                                  NaN
S2: 7 days, + calendar RSMix-uniform       0.1264 0.0012        0.234                             NaN                              NaN  317298                                -0.7                                  NaN
S2: 7 days, + calendar       RSMix-H       0.1271 0.0009        0.234                             NaN                           0.2119  318162                                -0.2                                  NaN
S2: 7 days, + calendar       RLinear       0.1275 0.0004        0.230                             NaN                           0.3648  145296                                 0.1                                  NaN
S2: 7 days, + calendar       DLinear       0.1447 0.0008        0.284                             NaN                           0.0000  290592                                13.7                                  NaN
S2: 7 days, + calendar SeasonalNaive       0.1793 0.0000        0.309                             NaN                           0.0000       0                                40.9                                  NaN
 S3: 1 day, + calendar      PRS-only       0.1261 0.0005        0.224                             NaN                           0.2186   14668                                 NaN                                  0.2
 S3: 1 day, + calendar       RSMix-H       0.1265 0.0004        0.224                             NaN                           0.1194   48143                                 NaN                                  0.5
 S3: 1 day, + calendar   RSMix-noPRS       0.1267 0.0003        0.222                             NaN                           0.4470   33010                                 NaN                                  0.7
 S3: 1 day, + calendar       RLinear       0.1268 0.0002        0.221                             NaN                           0.4166   20880                                 NaN                                  0.7
 S3: 1 day, + calendar RSMix-uniform       0.1276 0.0005        0.225                             NaN                              NaN   47711                                 NaN                                  1.3
 S3: 1 day, + calendar       RSMix-F       0.1279 0.0008        0.225                             NaN                           0.2023   47711                                 NaN                                  1.6
 S3: 1 day, + calendar       DLinear       0.1282 0.0003        0.232                             NaN                           0.4880   41760                                 NaN                                  1.8
 S3: 1 day, + calendar SeasonalNaive       0.1793 0.0000        0.309                             NaN                           0.0000       0                                 NaN                                 42.4
```

## Melbourne D2: server CPU temperature (64 servers, realistic)

```
              Scenario         Model  Test N-RMSE     SD  MAE (deg C)  vs earlier tuned RF (0.2002) %  RSMix-uniform vs this: paired p  Params  vs earlier tuned RF (0.2014) %  vs earlier tuned RF (0.2003) %
     S1: 7 days, basic       RLinear       0.1959 0.0009        1.484                            -2.2                           0.0324  145296                             NaN                             NaN
     S1: 7 days, basic   RSMix-noPRS       0.1977 0.0005        1.508                            -1.2                           0.0396  302853                             NaN                             NaN
     S1: 7 days, basic       DLinear       0.1986 0.0007        1.544                            -0.8                           0.0422  290592                             NaN                             NaN
     S1: 7 days, basic       RSMix-H       0.1987 0.0044        1.514                            -0.7                           0.0418  317095                             NaN                             NaN
     S1: 7 days, basic      PRS-only       0.2421 0.0095        1.660                            20.9                           0.5047   13345                             NaN                             NaN
     S1: 7 days, basic       RSMix-F       0.2456 0.0409        1.646                            22.7                           0.4592  316231                             NaN                             NaN
     S1: 7 days, basic RSMix-uniform       0.2466 0.0403        1.651                            23.2                              NaN  316231                             NaN                             NaN
     S1: 7 days, basic SeasonalNaive       0.2632 0.0000        2.075                            31.5                           0.4725       0                             NaN                             NaN
S2: 7 days, + calendar       RLinear       0.1959 0.0009        1.484                             NaN                           0.0240  145296                            -2.7                             NaN
S2: 7 days, + calendar   RSMix-noPRS       0.1977 0.0005        1.508                             NaN                           0.0337  302853                            -1.8                             NaN
S2: 7 days, + calendar       DLinear       0.1986 0.0007        1.544                             NaN                           0.0375  290592                            -1.4                             NaN
S2: 7 days, + calendar       RSMix-H       0.1998 0.0040        1.538                             NaN                           0.0432  317580                            -0.8                             NaN
S2: 7 days, + calendar       RSMix-F       0.2254 0.0138        1.626                             NaN                           0.1405  316716                            11.9                             NaN
S2: 7 days, + calendar RSMix-uniform       0.2294 0.0176        1.640                             NaN                              NaN  316716                            13.9                             NaN
S2: 7 days, + calendar SeasonalNaive       0.2632 0.0000        2.075                             NaN                           0.0308       0                            30.7                             NaN
S2: 7 days, + calendar      PRS-only       0.3449 0.0887        1.933                             NaN                           0.0616   13830                            71.3                             NaN
 S3: 1 day, + calendar   RSMix-noPRS       0.1939 0.0002        1.449                             NaN                           0.1887   33010                             NaN                            -3.2
 S3: 1 day, + calendar       RLinear       0.1945 0.0002        1.450                             NaN                           0.2034   20880                             NaN                            -2.9
 S3: 1 day, + calendar       DLinear       0.1949 0.0001        1.466                             NaN                           0.2166   41760                             NaN                            -2.7
 S3: 1 day, + calendar       RSMix-H       0.2057 0.0010        1.566                             NaN                           0.7184   47561                             NaN                             2.7
 S3: 1 day, + calendar RSMix-uniform       0.2099 0.0110        1.526                             NaN                              NaN   47129                             NaN                             4.8
 S3: 1 day, + calendar SeasonalNaive       0.2632 0.0000        2.075                             NaN                           0.0002       0                             NaN                            31.4
 S3: 1 day, + calendar       RSMix-F       0.3009 0.1101        1.755                             NaN                           0.1490   47129                             NaN                            50.2
 S3: 1 day, + calendar      PRS-only       0.4326 0.1582        1.960                             NaN                           0.2723   14086                             NaN                           116.0
```

## Contribution of the physics (PRS) expert on every dataset

Positive gain = removing the physics expert makes the error worse.

```
         Dataset Scenario  With physics  Without physics  Gain from physics %  paired p
Kula (benchmark)       S1        0.1088           0.1224                 12.6    0.0005
Kula (benchmark)       S2        0.1148           0.1224                  6.6    0.1311
Kula (benchmark)       S3        0.1114           0.1223                  9.7    0.0325
Kula (realistic)       S1        0.1195           0.1224                  2.4    0.4543
Kula (realistic)       S2        0.1151           0.1224                  6.4    0.0500
Kula (realistic)       S3        0.1196           0.1223                  2.2    0.4199
    D1 inlet air       S1        0.1266           0.1257                 -0.8    0.4030
    D1 inlet air       S2        0.1264           0.1257                 -0.6    0.6282
    D1 inlet air       S3        0.1276           0.1267                 -0.7    0.4470
          D2 CPU       S1        0.2466           0.1977                -19.8    0.0396
          D2 CPU       S2        0.2294           0.1977                -13.8    0.0337
          D2 CPU       S3        0.2099           0.1939                 -7.6    0.1887
```