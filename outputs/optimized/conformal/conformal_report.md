# Conformal P90 Report

Conformalized quantile regression for P90 travel time.

| Variant | n_train | n_cal | n_test | 未校準覆蓋率 | 校準後覆蓋率 | P50 MAE | 平均區間寬度 | Pinball |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 clean (train 2023, cal 2024, test 2025) | 16704 | 15552 | 15264 | 0.8631 | 0.9213 | 4.9274 | 7.3209 | 8.6227 |
| V2 practical (train 2023-2024, cal Q from 2024, test 2025) | 32256 | 15552 | 15264 | 0.8759 | 0.9241 | 4.4349 | 7.0873 | 7.6120 |

校準調整量 Q (alpha=0.1): 1.1981 分鐘
