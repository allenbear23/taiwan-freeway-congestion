# Nowcast Evaluation Report

Short-horizon congestion prediction using same-day traffic lags.

| horizon (slots) | n_train | n_test | macro_f1 | severe_recall | log_loss | brier | p50_mae | p90_coverage | ordinal_mae | p90_pinball |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 (15min) | 31920 | 15105 | 0.8955 | 0.9512 | 0.1384 | 0.0820 | 0.9440 | 0.9085 | 0.0561 | 0.2562 |
| 2 (30min) | 31584 | 14946 | 0.8079 | 0.9154 | 0.2038 | 0.1177 | 1.3820 | 0.9022 | 0.0796 | 0.4041 |
| 4 (60min) | 30912 | 14628 | 0.6933 | 0.8350 | 0.2967 | 0.1673 | 1.9883 | 0.8990 | 0.1155 | 0.5991 |

Elapsed: 138.6s