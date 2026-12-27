# CTR Offline Evaluation Report

## Global metrics (test split)

| model | auc | logloss | ne | ece | gauc | calibration_ratio | volume |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dlrm | 0.5486 | 0.1740 | 1.0083 | 0.0095 | 0.5488 | 0.8452 | 95046 |
| logistic_regression | 0.5720 | 0.1828 | 1.0590 | 0.0205 | 0.5687 | 0.8601 | 95046 |
| lightgbm | 0.5847 | 0.1718 | 0.9955 | 0.0079 | 0.5808 | 0.8093 | 95046 |

## Slice analysis

Flags: `calibration` = ratio outside [0.9, 1.1]; `auc_below_global` = AUC > 2 points below the global value.

### user_segment_decile — dlrm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| user_segment_decile_0 | 86545 | 0.5489 | 0.1732 | 1.0078 | 0.8507 | calibration |
| user_segment_decile_1 | 3237 | 0.5436 | 0.1871 | 1.0124 | 0.7954 | calibration |
| user_segment_decile_2 | 1632 | 0.5749 | 0.1475 | 1.0007 | 1.0438 | — |
| user_segment_decile_3 | 1071 | 0.4487 | 0.1729 | 1.0454 | 0.8547 | calibration, auc_below_global |
| user_segment_decile_4 | 773 | 0.5526 | 0.1939 | 1.0089 | 0.7040 | calibration |
| user_segment_decile_5 | 594 | 0.5756 | 0.1814 | 1.0089 | 0.7553 | calibration |
| user_segment_decile_6 | 435 | 0.6607 | 0.2120 | 0.9931 | 0.5925 | calibration |
| user_segment_decile_7 | 364 | 0.5446 | 0.2142 | 1.0453 | 0.6316 | calibration |
| user_segment_decile_8 | 198 | 0.5625 | 0.2774 | 1.0858 | 0.4514 | calibration |
| user_segment_decile_9 | 197 | 0.5298 | 0.1739 | 1.0236 | 0.8212 | calibration |

### user_segment_decile — logistic_regression

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| user_segment_decile_0 | 86545 | 0.5744 | 0.1814 | 1.0550 | 0.8683 | calibration |
| user_segment_decile_1 | 3237 | 0.5442 | 0.2048 | 1.1085 | 0.7826 | calibration, auc_below_global |
| user_segment_decile_2 | 1632 | 0.5503 | 0.1604 | 1.0882 | 0.9860 | auc_below_global |
| user_segment_decile_3 | 1071 | 0.5336 | 0.1874 | 1.1327 | 0.9238 | auc_below_global |
| user_segment_decile_4 | 773 | 0.5370 | 0.2122 | 1.1041 | 0.6662 | calibration, auc_below_global |
| user_segment_decile_5 | 594 | 0.5381 | 0.1971 | 1.0963 | 0.7480 | calibration, auc_below_global |
| user_segment_decile_6 | 435 | 0.5824 | 0.2283 | 1.0697 | 0.5763 | calibration |
| user_segment_decile_7 | 364 | 0.5521 | 0.2268 | 1.1068 | 0.5804 | calibration |
| user_segment_decile_8 | 198 | 0.6180 | 0.2825 | 1.1059 | 0.5084 | calibration |
| user_segment_decile_9 | 197 | 0.6534 | 0.1725 | 1.0155 | 0.8398 | calibration |

### user_segment_decile — lightgbm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| user_segment_decile_0 | 86545 | 0.5873 | 0.1710 | 0.9945 | 0.8128 | calibration |
| user_segment_decile_1 | 3237 | 0.5437 | 0.1866 | 1.0100 | 0.7649 | calibration, auc_below_global |
| user_segment_decile_2 | 1632 | 0.5399 | 0.1473 | 0.9997 | 0.9943 | auc_below_global |
| user_segment_decile_3 | 1071 | 0.5604 | 0.1655 | 1.0006 | 0.8417 | calibration, auc_below_global |
| user_segment_decile_4 | 773 | 0.5465 | 0.1953 | 1.0163 | 0.7066 | calibration, auc_below_global |
| user_segment_decile_5 | 594 | 0.5639 | 0.1806 | 1.0048 | 0.7754 | calibration, auc_below_global |
| user_segment_decile_6 | 435 | 0.6375 | 0.2156 | 1.0099 | 0.6069 | calibration |
| user_segment_decile_7 | 364 | 0.6111 | 0.2076 | 1.0129 | 0.6229 | calibration |
| user_segment_decile_8 | 198 | 0.5850 | 0.2696 | 1.0553 | 0.4696 | calibration |
| user_segment_decile_9 | 197 | 0.6052 | 0.1678 | 0.9877 | 0.8106 | calibration |


### placement_decile — dlrm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| placement_decile_0 | 87216 | 0.5505 | 0.1733 | 1.0077 | 0.8463 | calibration |
| placement_decile_1 | 2885 | 0.5641 | 0.1978 | 1.0083 | 0.7618 | calibration |
| placement_decile_2 | 1481 | 0.4770 | 0.1704 | 1.0311 | 0.9272 | auc_below_global |
| placement_decile_3 | 995 | 0.5010 | 0.1582 | 1.0168 | 0.9952 | auc_below_global |
| placement_decile_4 | 727 | 0.5833 | 0.1625 | 0.9957 | 0.9328 | — |
| placement_decile_5 | 571 | 0.4490 | 0.1633 | 1.0361 | 0.9692 | auc_below_global |
| placement_decile_6 | 404 | 0.4044 | 0.1931 | 1.0599 | 0.7821 | calibration, auc_below_global |
| placement_decile_7 | 364 | 0.5657 | 0.2538 | 1.0445 | 0.5265 | calibration |
| placement_decile_8 | 202 | 0.6658 | 0.1296 | 0.9694 | 1.1422 | calibration |
| placement_decile_9 | 201 | 0.4959 | 0.1889 | 1.0329 | 0.8317 | calibration, auc_below_global |

### placement_decile — logistic_regression

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| placement_decile_0 | 87216 | 0.5718 | 0.1818 | 1.0574 | 0.8603 | calibration |
| placement_decile_1 | 2885 | 0.5926 | 0.2110 | 1.0754 | 0.7687 | calibration |
| placement_decile_2 | 1481 | 0.5437 | 0.1816 | 1.0990 | 0.9490 | auc_below_global |
| placement_decile_3 | 995 | 0.5577 | 0.1687 | 1.0842 | 1.0303 | — |
| placement_decile_4 | 727 | 0.5040 | 0.1813 | 1.1107 | 0.9898 | auc_below_global |
| placement_decile_5 | 571 | 0.6418 | 0.1603 | 1.0172 | 1.0482 | — |
| placement_decile_6 | 404 | 0.5420 | 0.2014 | 1.1054 | 0.8567 | calibration, auc_below_global |
| placement_decile_7 | 364 | 0.5419 | 0.2809 | 1.1558 | 0.5471 | calibration, auc_below_global |
| placement_decile_8 | 202 | 0.6267 | 0.1280 | 0.9570 | 1.1802 | calibration |
| placement_decile_9 | 201 | 0.7089 | 0.1732 | 0.9473 | 0.7623 | calibration |

### placement_decile — lightgbm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| placement_decile_0 | 87216 | 0.5845 | 0.1712 | 0.9954 | 0.8115 | calibration |
| placement_decile_1 | 2885 | 0.5747 | 0.1973 | 1.0057 | 0.7172 | calibration |
| placement_decile_2 | 1481 | 0.5718 | 0.1650 | 0.9982 | 0.8664 | calibration |
| placement_decile_3 | 995 | 0.6192 | 0.1530 | 0.9832 | 0.9355 | — |
| placement_decile_4 | 727 | 0.4863 | 0.1655 | 1.0141 | 0.8900 | calibration, auc_below_global |
| placement_decile_5 | 571 | 0.6843 | 0.1528 | 0.9699 | 0.9116 | — |
| placement_decile_6 | 404 | 0.6213 | 0.1803 | 0.9896 | 0.7568 | calibration |
| placement_decile_7 | 364 | 0.6025 | 0.2527 | 1.0400 | 0.5020 | calibration |
| placement_decile_8 | 202 | 0.6879 | 0.1265 | 0.9458 | 1.1298 | calibration |
| placement_decile_9 | 201 | 0.5868 | 0.1827 | 0.9991 | 0.7213 | calibration |


### pit_impression_decile — dlrm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| pit_impression_decile_0 | 24291 | 0.5593 | 0.1784 | 1.0091 | 0.7664 | calibration |
| pit_impression_decile_1 | 14832 | 0.5431 | 0.1568 | 1.0069 | 0.9669 | — |
| pit_impression_decile_2 | 10280 | 0.5435 | 0.1816 | 1.0153 | 0.7863 | calibration |
| pit_impression_decile_3 | 10056 | 0.5675 | 0.1711 | 0.9985 | 0.8439 | calibration |
| pit_impression_decile_4 | 9091 | 0.5434 | 0.1736 | 1.0080 | 0.8921 | calibration |
| pit_impression_decile_5 | 7625 | 0.5749 | 0.1806 | 0.9994 | 0.8426 | calibration |
| pit_impression_decile_6 | 5938 | 0.5165 | 0.1937 | 1.0218 | 0.8056 | calibration, auc_below_global |
| pit_impression_decile_7 | 4697 | 0.5174 | 0.1612 | 1.0175 | 1.0185 | auc_below_global |
| pit_impression_decile_8 | 4216 | 0.5000 | 0.1752 | 1.0230 | 0.8876 | calibration, auc_below_global |
| pit_impression_decile_9 | 4020 | 0.5767 | 0.1728 | 1.0001 | 0.8480 | calibration |

### pit_impression_decile — logistic_regression

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| pit_impression_decile_0 | 24291 | 0.5569 | 0.1882 | 1.0645 | 0.8537 | calibration |
| pit_impression_decile_1 | 14832 | 0.6033 | 0.1608 | 1.0327 | 0.9279 | — |
| pit_impression_decile_2 | 10280 | 0.5607 | 0.1918 | 1.0726 | 0.7735 | calibration |
| pit_impression_decile_3 | 10056 | 0.5724 | 0.1803 | 1.0524 | 0.8633 | calibration |
| pit_impression_decile_4 | 9091 | 0.5835 | 0.1806 | 1.0485 | 0.8980 | calibration |
| pit_impression_decile_5 | 7625 | 0.5915 | 0.1891 | 1.0470 | 0.8550 | calibration |
| pit_impression_decile_6 | 5938 | 0.5619 | 0.2036 | 1.0740 | 0.8263 | calibration |
| pit_impression_decile_7 | 4697 | 0.5716 | 0.1678 | 1.0591 | 0.9299 | — |
| pit_impression_decile_8 | 4216 | 0.5559 | 0.1859 | 1.0856 | 0.8376 | calibration |
| pit_impression_decile_9 | 4020 | 0.5434 | 0.1909 | 1.1048 | 0.8391 | calibration, auc_below_global |

### pit_impression_decile — lightgbm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| pit_impression_decile_0 | 24291 | 0.5861 | 0.1762 | 0.9969 | 0.7836 | calibration |
| pit_impression_decile_1 | 14832 | 0.6101 | 0.1534 | 0.9851 | 0.8970 | calibration |
| pit_impression_decile_2 | 10280 | 0.5740 | 0.1789 | 1.0000 | 0.7657 | calibration |
| pit_impression_decile_3 | 10056 | 0.5739 | 0.1709 | 0.9974 | 0.8085 | calibration |
| pit_impression_decile_4 | 9091 | 0.5860 | 0.1712 | 0.9940 | 0.8252 | calibration |
| pit_impression_decile_5 | 7625 | 0.5918 | 0.1800 | 0.9963 | 0.7711 | calibration |
| pit_impression_decile_6 | 5938 | 0.5681 | 0.1908 | 1.0067 | 0.7360 | calibration |
| pit_impression_decile_7 | 4697 | 0.6021 | 0.1566 | 0.9881 | 0.9260 | — |
| pit_impression_decile_8 | 4216 | 0.5503 | 0.1714 | 1.0010 | 0.8367 | calibration, auc_below_global |
| pit_impression_decile_9 | 4020 | 0.5498 | 0.1737 | 1.0052 | 0.8183 | calibration, auc_below_global |


### time_of_day — dlrm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| time_of_day_00-03 | 15886 | 0.5517 | 0.1816 | 1.0093 | 0.7967 | calibration |
| time_of_day_04-07 | 16050 | 0.5483 | 0.1726 | 1.0086 | 0.8577 | calibration |
| time_of_day_08-11 | 15816 | 0.5281 | 0.1735 | 1.0159 | 0.8525 | calibration, auc_below_global |
| time_of_day_12-15 | 15890 | 0.5468 | 0.1689 | 1.0076 | 0.8803 | calibration |
| time_of_day_16-19 | 15571 | 0.5612 | 0.1721 | 1.0018 | 0.8487 | calibration |
| time_of_day_20-23 | 15833 | 0.5556 | 0.1755 | 1.0072 | 0.8399 | calibration |

### time_of_day — logistic_regression

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| time_of_day_00-03 | 15886 | 0.5565 | 0.1932 | 1.0741 | 0.8083 | calibration |
| time_of_day_04-07 | 16050 | 0.5588 | 0.1832 | 1.0707 | 0.8758 | calibration |
| time_of_day_08-11 | 15816 | 0.5724 | 0.1803 | 1.0553 | 0.8798 | calibration |
| time_of_day_12-15 | 15890 | 0.5809 | 0.1764 | 1.0522 | 0.8884 | calibration |
| time_of_day_16-19 | 15571 | 0.5954 | 0.1789 | 1.0413 | 0.8581 | calibration |
| time_of_day_20-23 | 15833 | 0.5701 | 0.1847 | 1.0598 | 0.8547 | calibration |

### time_of_day — lightgbm

| slice | volume | auc | logloss | ne | calibration_ratio | flags |
| --- | --- | --- | --- | --- | --- | --- |
| time_of_day_00-03 | 15886 | 0.5805 | 0.1798 | 0.9994 | 0.7661 | calibration |
| time_of_day_04-07 | 16050 | 0.5691 | 0.1710 | 0.9992 | 0.8174 | calibration |
| time_of_day_08-11 | 15816 | 0.5816 | 0.1699 | 0.9944 | 0.8185 | calibration |
| time_of_day_12-15 | 15890 | 0.5892 | 0.1664 | 0.9929 | 0.8426 | calibration |
| time_of_day_16-19 | 15571 | 0.5996 | 0.1705 | 0.9925 | 0.8135 | calibration |
| time_of_day_20-23 | 15833 | 0.5890 | 0.1734 | 0.9949 | 0.8015 | calibration |

## Two-stage pipeline (retrieval → ranking)

- test positive queries: 3942
- retrieval recall@10: 0.0000
- retrieval recall@50: 0.0000
- retrieval recall@100: 0.0000
- most-clicked ads recall@10: 0.0662
- most-clicked ads recall@50: 0.1449
- most-clicked ads recall@100: 0.1910
- shortlist MRR@100: 0.0000
- shortlist precision@1: 0.0000
- Retrieval recall@k caps the achievable top-line quality: a positive whose ad is not retrieved can never be ranked by the downstream ranker, however good it is.
