# CTR Offline Evaluation Report

## Global metrics (test split)

| model | auc | logloss | ne | ece | gauc | calibration_ratio | volume |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dlrm | 0.7114 | 0.1388 | 0.9360 | 0.0065 | 0.7096 | 1.1166 | 200000 |
| logistic_regression | 0.7276 | 0.1383 | 0.9328 | 0.0081 | 0.7251 | 0.9699 | 200000 |
| lightgbm | 0.7442 | 0.1343 | 0.9058 | 0.0021 | 0.7409 | 0.9840 | 200000 |

## Slice analysis

Flags: `calibration` = ratio outside [0.9, 1.1]; `auc_below_global` = AUC > 2 points below the global value.

### user_segment_decile — dlrm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| user_segment_decile_0 | 189005 | 0.7130 | 0.1384 | 0.9344 | 1.1112 | calibration |
| user_segment_decile_1 | 4598 | 0.6735 | 0.1558 | 0.9720 | 1.1152 | calibration, auc_below_global |
| user_segment_decile_2 | 2099 | 0.6807 | 0.1501 | 0.9547 | 1.1539 | calibration, auc_below_global |
| user_segment_decile_3 | 1374 | 0.6850 | 0.1231 | 0.9935 | 1.6245 | calibration, auc_below_global |
| user_segment_decile_4 | 995 | 0.6650 | 0.1355 | 0.9768 | 1.2643 | calibration, auc_below_global |
| user_segment_decile_5 | 698 | 0.7128 | 0.1244 | 0.9566 | 1.4389 | calibration |
| user_segment_decile_6 | 522 | 0.7650 | 0.1412 | 0.9029 | 1.1553 | calibration |
| user_segment_decile_7 | 347 | 0.6279 | 0.1757 | 0.9865 | 0.9919 | auc_below_global |
| user_segment_decile_8 | 235 | 0.8446 | 0.1359 | 0.8361 | 1.0361 | — |
| user_segment_decile_9 | 127 | 0.4048 | 0.0714 | 1.5517 | 5.2281 | calibration, auc_below_global |

### user_segment_decile — logistic_regression

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| user_segment_decile_0 | 189005 | 0.7286 | 0.1380 | 0.9316 | 0.9661 | — |
| user_segment_decile_1 | 4598 | 0.7247 | 0.1522 | 0.9496 | 1.0109 | — |
| user_segment_decile_2 | 2099 | 0.6711 | 0.1558 | 0.9907 | 0.9169 | auc_below_global |
| user_segment_decile_3 | 1374 | 0.7311 | 0.1158 | 0.9345 | 1.3059 | calibration |
| user_segment_decile_4 | 995 | 0.6551 | 0.1365 | 0.9837 | 1.1268 | calibration, auc_below_global |
| user_segment_decile_5 | 698 | 0.7897 | 0.1166 | 0.8964 | 1.2675 | calibration |
| user_segment_decile_6 | 522 | 0.7330 | 0.1456 | 0.9314 | 0.8705 | calibration |
| user_segment_decile_7 | 347 | 0.6494 | 0.1747 | 0.9810 | 0.8105 | calibration, auc_below_global |
| user_segment_decile_8 | 235 | 0.8235 | 0.1360 | 0.8368 | 0.8105 | calibration |
| user_segment_decile_9 | 127 | 0.4206 | 0.0718 | 1.5606 | 4.5287 | calibration, auc_below_global |

### user_segment_decile — lightgbm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| user_segment_decile_0 | 189005 | 0.7451 | 0.1340 | 0.9050 | 0.9805 | — |
| user_segment_decile_1 | 4598 | 0.7491 | 0.1459 | 0.9099 | 1.0000 | — |
| user_segment_decile_2 | 2099 | 0.6938 | 0.1489 | 0.9470 | 0.9210 | auc_below_global |
| user_segment_decile_3 | 1374 | 0.6750 | 0.1183 | 0.9549 | 1.3704 | calibration, auc_below_global |
| user_segment_decile_4 | 995 | 0.7110 | 0.1282 | 0.9238 | 1.1370 | calibration, auc_below_global |
| user_segment_decile_5 | 698 | 0.8385 | 0.1121 | 0.8624 | 1.2459 | calibration |
| user_segment_decile_6 | 522 | 0.7390 | 0.1375 | 0.8799 | 0.9517 | — |
| user_segment_decile_7 | 347 | 0.6924 | 0.1700 | 0.9548 | 0.8615 | calibration, auc_below_global |
| user_segment_decile_8 | 235 | 0.7581 | 0.1477 | 0.9087 | 0.8793 | calibration |
| user_segment_decile_9 | 127 | 0.6429 | 0.0663 | 1.4419 | 5.0045 | calibration, auc_below_global |


### placement_decile — dlrm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| placement_decile_0 | 134828 | 0.7128 | 0.1401 | 0.9340 | 1.1149 | calibration |
| placement_decile_1 | 42856 | 0.7126 | 0.1371 | 0.9381 | 1.1152 | calibration |
| placement_decile_2 | 18272 | 0.6969 | 0.1355 | 0.9454 | 1.1099 | calibration |
| placement_decile_3 | 2445 | 0.7138 | 0.1054 | 0.9396 | 1.2991 | calibration |
| placement_decile_4 | 1171 | 0.6569 | 0.1544 | 0.9812 | 1.1868 | calibration, auc_below_global |
| placement_decile_5 | 333 | 0.7548 | 0.1633 | 0.9365 | 1.1487 | calibration |
| placement_decile_6 | 52 | 0.7415 | 0.2077 | 0.9415 | 1.1064 | calibration |
| placement_decile_7 | 26 | 0.7200 | 0.1581 | 0.9696 | 1.3886 | calibration |
| placement_decile_8 | 13 | 0.6667 | 0.2468 | 0.9102 | 0.8212 | calibration, auc_below_global |
| placement_decile_9 | 4 | — | 0.0265 | — | — | — |

### placement_decile — logistic_regression

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| placement_decile_0 | 134828 | 0.7276 | 0.1399 | 0.9328 | 0.9597 | — |
| placement_decile_1 | 42856 | 0.7331 | 0.1355 | 0.9271 | 0.9839 | — |
| placement_decile_2 | 18272 | 0.7124 | 0.1353 | 0.9437 | 0.9904 | — |
| placement_decile_3 | 2445 | 0.7371 | 0.1059 | 0.9437 | 1.0412 | — |
| placement_decile_4 | 1171 | 0.6918 | 0.1534 | 0.9746 | 1.2203 | calibration, auc_below_global |
| placement_decile_5 | 333 | 0.7635 | 0.1599 | 0.9167 | 1.0050 | — |
| placement_decile_6 | 52 | 0.7415 | 0.2212 | 1.0028 | 0.7023 | calibration |
| placement_decile_7 | 26 | 0.6000 | 0.2066 | 1.2675 | 1.9349 | calibration, auc_below_global |
| placement_decile_8 | 13 | 0.4167 | 0.3304 | 1.2182 | 0.4806 | calibration, auc_below_global |
| placement_decile_9 | 4 | — | 0.0227 | — | — | — |

### placement_decile — lightgbm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| placement_decile_0 | 134828 | 0.7446 | 0.1358 | 0.9051 | 0.9758 | — |
| placement_decile_1 | 42856 | 0.7494 | 0.1322 | 0.9044 | 1.0025 | — |
| placement_decile_2 | 18272 | 0.7271 | 0.1312 | 0.9151 | 1.0037 | — |
| placement_decile_3 | 2445 | 0.7491 | 0.1013 | 0.9027 | 1.0529 | — |
| placement_decile_4 | 1171 | 0.7088 | 0.1465 | 0.9311 | 0.9645 | auc_below_global |
| placement_decile_5 | 333 | 0.8009 | 0.1571 | 0.9012 | 0.8785 | calibration |
| placement_decile_6 | 52 | 0.6463 | 0.2300 | 1.0426 | 0.6467 | calibration, auc_below_global |
| placement_decile_7 | 26 | 0.5600 | 0.1741 | 1.0682 | 0.9828 | auc_below_global |
| placement_decile_8 | 13 | 0.7500 | 0.2675 | 0.9865 | 0.4267 | calibration |
| placement_decile_9 | 4 | — | 0.0155 | — | — | — |


### pit_impression_decile — dlrm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| pit_impression_decile_0 | 79669 | 0.7218 | 0.1216 | 0.9314 | 1.0282 | — |
| pit_impression_decile_1 | 73287 | 0.7073 | 0.1544 | 0.9337 | 1.1686 | calibration |
| pit_impression_decile_2 | 12367 | 0.7053 | 0.1430 | 0.9422 | 1.0924 | — |
| pit_impression_decile_3 | 7323 | 0.6593 | 0.1369 | 0.9837 | 1.2570 | calibration, auc_below_global |
| pit_impression_decile_4 | 6927 | 0.6676 | 0.1537 | 0.9749 | 1.1138 | calibration, auc_below_global |
| pit_impression_decile_5 | 6642 | 0.7005 | 0.1482 | 0.9413 | 1.0662 | — |
| pit_impression_decile_6 | 4287 | 0.6838 | 0.1514 | 0.9642 | 1.1742 | calibration, auc_below_global |
| pit_impression_decile_7 | 3490 | 0.6970 | 0.1340 | 0.9504 | 1.2894 | calibration |
| pit_impression_decile_8 | 3217 | 0.7181 | 0.1271 | 0.9470 | 1.3007 | calibration |
| pit_impression_decile_9 | 2791 | 0.7107 | 0.1456 | 0.9355 | 1.1077 | calibration |

### pit_impression_decile — logistic_regression

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| pit_impression_decile_0 | 79669 | 0.7280 | 0.1213 | 0.9290 | 0.9811 | — |
| pit_impression_decile_1 | 73287 | 0.7335 | 0.1536 | 0.9289 | 0.9500 | — |
| pit_impression_decile_2 | 12367 | 0.7261 | 0.1408 | 0.9281 | 0.9932 | — |
| pit_impression_decile_3 | 7323 | 0.6725 | 0.1368 | 0.9834 | 1.0184 | auc_below_global |
| pit_impression_decile_4 | 6927 | 0.6899 | 0.1550 | 0.9831 | 0.8857 | calibration, auc_below_global |
| pit_impression_decile_5 | 6642 | 0.7095 | 0.1514 | 0.9616 | 0.9839 | — |
| pit_impression_decile_6 | 4287 | 0.7117 | 0.1498 | 0.9538 | 1.0336 | — |
| pit_impression_decile_7 | 3490 | 0.6901 | 0.1354 | 0.9604 | 1.0341 | auc_below_global |
| pit_impression_decile_8 | 3217 | 0.7521 | 0.1229 | 0.9157 | 1.1358 | calibration |
| pit_impression_decile_9 | 2791 | 0.7175 | 0.1455 | 0.9348 | 0.9227 | — |

### pit_impression_decile — lightgbm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| pit_impression_decile_0 | 79669 | 0.7457 | 0.1183 | 0.9061 | 0.9931 | — |
| pit_impression_decile_1 | 73287 | 0.7457 | 0.1492 | 0.9023 | 0.9596 | — |
| pit_impression_decile_2 | 12367 | 0.7545 | 0.1364 | 0.8991 | 0.9975 | — |
| pit_impression_decile_3 | 7323 | 0.7023 | 0.1306 | 0.9386 | 1.0734 | auc_below_global |
| pit_impression_decile_4 | 6927 | 0.7164 | 0.1476 | 0.9359 | 0.9613 | auc_below_global |
| pit_impression_decile_5 | 6642 | 0.7169 | 0.1464 | 0.9302 | 0.9719 | auc_below_global |
| pit_impression_decile_6 | 4287 | 0.7279 | 0.1439 | 0.9163 | 1.0154 | — |
| pit_impression_decile_7 | 3490 | 0.7015 | 0.1318 | 0.9353 | 1.0917 | auc_below_global |
| pit_impression_decile_8 | 3217 | 0.7353 | 0.1229 | 0.9156 | 1.1720 | calibration |
| pit_impression_decile_9 | 2791 | 0.7489 | 0.1395 | 0.8963 | 0.9536 | — |


## Two-stage pipeline (retrieval → ranking)

- test positive queries: 6792
- retrieval recall@10: 0.6767
- retrieval recall@50: 0.7438
- retrieval recall@100: 0.7641
- most-clicked ads recall@10: 0.4904
- most-clicked ads recall@50: 0.6886
- most-clicked ads recall@100: 0.7338
- shortlist MRR@100: 0.5033
- shortlist precision@1: 0.2437
- Retrieval recall@k caps the achievable top-line quality: a positive whose ad is not retrieved can never be ranked by the downstream ranker, however good it is.
