# -- coding: utf-8 --
"""V3 消融：只測「單項有效」的特徵組組合，不再全加。

依據 logs_optimize_v2.txt（2025 fold）：
 C macro 0.5301 severe 0.5267 p50 4.2752
 C+WX macro 0.5053 severe 0.5224 p50 5.1335 <- 變差，剔除
 C+CAL macro 0.5392 severe 0.5380 p50 4.0545 <- 有效
 C+SP macro 0.5214 severe 0.5310 p50 4.1880 <- 微差
 C+TR macro 0.5265 severe 0.5456 p50 4.3320 <- 混合
 C+STRUCT macro 0.5438 severe 0.5397 p50 4.2277 <- 最好
 V2 (全加) macro 0.5287 severe 0.5305 p50 4.4349 <- 全加反而輸給單項

假設：CAL + STRUCT 是互補的（行事曆解釋「哪天」，STRUCT 解釋「哪條走廊」），
WX 是噪音，應該先剔除再組合。
輸出：outputs/optimized_v3/ablation_v3.csv
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optimize_v2 as o2

OUT = Path("outputs/optimized_v3")
OUT.mkdir(parents=True, exist_ok=True)

FEATURE_SETS_V3 = {
    "C+CAL+STRUCT": o2.BASE_C + o2.CAL + o2.STRUCT,
    "C+CAL+SP+STRUCT": o2.BASE_C + o2.CAL + o2.SPATIAL + o2.STRUCT,
    "C+STRUCT+TR": o2.BASE_C + o2.STRUCT + o2.TRENDS,
    "C+CAL+STRUCT+TR": o2.BASE_C + o2.CAL + o2.STRUCT + o2.TRENDS,
    "C+CAL+STRUCT+SP+TR": o2.BASE_C + o2.CAL + o2.STRUCT + o2.SPATIAL + o2.TRENDS,
}


def main():
    rows = []
    for tag in ("2025", "2024"):
        tr, te = o2.load_split(tag)
        for name, feats in FEATURE_SETS_V3.items():
            print(f"[ablation-v3 {tag}] {name} ...", flush=True)
            m, res, sel = o2.run_ablation(tr, te, feats, o2.DEFAULT_PARAMS, o2.REG_BASE, cw=None, tag=name)
            if m is None:
                print(" skipped (no usable features)", flush=True)
                continue
            row = {"fold": tag, "feature_set": name, "n_features": len(sel)}
            row.update(m)
            rows.append(row)
            print(f" macro_f1={m['macro_f1']:.4f} severe_recall={m['severe_recall']:.4f} "
                  f"severe_precision={m['severe_precision']:.4f} p50_mae={m['p50_mae']:.4f} "
                  f"p90_cov={m['p90_coverage']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ablation_v3.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print(f"寫入 {OUT / 'ablation_v3.csv'}")


if __name__ == "__main__":
    main()