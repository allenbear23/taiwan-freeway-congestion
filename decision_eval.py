# -*- coding: utf-8 -*-
"""決策導向評估：嚴重壅塞閾值掃描、反事實出發節省、SHAP 解釋。

本模組回答的是「模型拿來用會怎樣」，而不是「指標好不好看」：
``threshold_scan`` 幫營運方在「漏報嚴重壅塞」與「誤報」之間選一個
運作點；``counterfactual_departure_savings`` 估算「照模型建議的
時段出發，旅行時間能省多少」；``shap_summary`` 解釋分類器
（模型 C）是靠哪些特徵判斷壅塞等級的。

防洩漏提醒（使用時務必遵守）
----------------------------
* 閾值只能用**驗證集**選，選定後在**測試集**上報一次結果。
  ``threshold_scan`` 本身不碰測試集選擇邏輯：呼叫端先在驗證集
  上呼叫它取 ``best_threshold``，再把該閾值套到測試集計算
  precision / recall。絕對不要在測試集上掃描後挑最好的報。
* ``counterfactual_departure_savings`` 的「建議時段」只能用
  D-1 前可取得的預測（這裡是 ``p50``）產生；真實旅行時間只在
  **評估計分**時使用，絕不能拿來挑建議時段，否則節省數字是
  用未來資訊算出來的假效益。
* SHAP 解釋的是模型 C 分類器在抽樣資料上的行為，不是因果效應；
  抽樣邏輯由呼叫端決定（例如按走廊 / 壅塞等級分層抽樣），並在
  報告中註明抽樣方式與樣本數。

本模組的 ``threshold_scan`` 與 ``counterfactual_departure_savings``
只依賴 numpy / pandas；``shap_summary`` 在函式內才 import shap，
所以沒裝 shap 也能 import 本模組、跑前兩個函式。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "threshold_scan",
    "counterfactual_departure_savings",
    "shap_summary",
]


def _as_float_array(values, name: str) -> np.ndarray:
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 無法轉成數值陣列：{exc}") from exc
    if arr.size == 0:
        raise ValueError(f"{name} 不可為空")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 含有 NaN 或 inf，請先清理再呼叫")
    return arr


def threshold_scan(y_true_severe, proba_severe, thresholds=None) -> dict:
    """掃描「嚴重壅塞（y >= 2）」的決策閾值，回傳各閾值表現與運作點。

    嚴重機率定義為分類器四類機率中 ``prob_class_2 + prob_class_3``
    （由呼叫端先加總後傳入）；預測為嚴重若 ``proba_severe >= threshold``。

    Parameters
    ----------
    y_true_severe : array-like of 0/1
        真實是否嚴重壅塞（``y_true_class >= 2``）。
    proba_severe : array-like of float in [0, 1]
        模型預測的嚴重機率。
    thresholds : array-like of float, optional
        要掃描的閾值；預設 ``0.05, 0.10, ..., 0.95``。若呼叫端想
        掃更細的網格，自行傳入即可。

    Returns
    -------
    dict
        ``{"table": DataFrame, "best_threshold": float | None,
        "best": dict | None}``。``table`` 每列一閾值，欄位為
        ``threshold, tp, fp, fn, tn, precision, recall, f1,
        n_pred_positive``，依閾值遞增排序。``best`` 為運作點那列
        轉成的 dict。
        運作點定義：**severe recall >= 0.7 且 precision 最高**；
        precision 相同時取 F1 較高者，再相同取閾值較小者。
        若沒有任何閾值達到 recall >= 0.7，``best_threshold`` 與
        ``best`` 皆為 ``None``——此時請回報「無滿足 recall 門檻的
        運作點」，不要默默放寬門檻。

    Notes
    -----
    沒有任何預測為正時 precision 定義為 0.0（而非 NaN），以便
    排序比較；該列的 ``n_pred_positive`` 為 0，呼叫端看得出。
    **驗證集選閾值、測試集報結果**：本函式不區分驗證 / 測試，
    呼叫端必須只把驗證集餵進來選閾值，見模組 docstring。
    """
    y = _as_float_array(y_true_severe, "y_true_severe")
    p = _as_float_array(proba_severe, "proba_severe")
    if y.shape != p.shape:
        raise ValueError("y_true_severe 與 proba_severe 長度不一致")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("y_true_severe 必須只含 0 / 1")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("proba_severe 必須在 [0, 1] 之間")
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    thresholds = _as_float_array(thresholds, "thresholds")
    if np.any((thresholds < 0.0) | (thresholds > 1.0)):
        raise ValueError("thresholds 必須在 [0, 1] 之間")

    y_bool = y.astype(bool)
    rows = []
    for thr in thresholds:
        pred = p >= float(thr)
        tp = int(np.sum(pred & y_bool))
        fp = int(np.sum(pred & ~y_bool))
        fn = int(np.sum(~pred & y_bool))
        tn = int(np.sum(~pred & ~y_bool))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        rows.append({
            "threshold": float(thr), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": float(precision), "recall": float(recall),
            "f1": float(f1), "n_pred_positive": tp + fp,
        })
    table = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)

    eligible = table[table["recall"] >= 0.7]
    if eligible.empty:
        return {"table": table, "best_threshold": None, "best": None}
    best_row = (eligible.sort_values(
        ["precision", "f1", "threshold"],
        ascending=[False, False, True]).iloc[0])
    return {"table": table,
            "best_threshold": float(best_row["threshold"]),
            "best": {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                     for k, v in best_row.to_dict().items()}}


def _resolve_true_travel(pred_df: pd.DataFrame, true_travel):
    """把第二參數解析成與 pred_df 等長的真實旅行時間陣列。

    接受：與列對齊的 array-like / Series；含 ``travel_time_min``
    欄位的 DataFrame；或 ``pred_df`` 內的欄位名稱字串。
    """
    if isinstance(true_travel, str):
        if true_travel not in pred_df.columns:
            raise ValueError(f"pred_df 沒有欄位 {true_travel!r}")
        values = pred_df[true_travel]
    elif isinstance(true_travel, pd.DataFrame):
        if "travel_time_min" in true_travel.columns:
            values = true_travel["travel_time_min"]
        elif true_travel.shape[1] == 1:
            values = true_travel.iloc[:, 0]
        else:
            raise ValueError("true_travel 為 DataFrame 時須含 travel_time_min "
                             "欄位或恰好一欄")
    else:
        values = true_travel
    arr = _as_float_array(values, "true_travel")
    if arr.shape[0] != len(pred_df):
        raise ValueError(
            f"true_travel 長度 {arr.shape[0]} 與 pred_df 列數 {len(pred_df)} 不一致")
    return arr


def counterfactual_departure_savings(pred_df: pd.DataFrame, true_travel,
                                     top_k: int = 3) -> dict:
    """反事實出發節省：照模型建議時段出發，能比當日最塞省多少？

    對每個（日期、走廊），用預測 ``p50`` 最小的 ``top_k`` 個時段
    當「建議出發時段」（p50 相同時取較早時段，結果可重現），再用
    真實旅行時間計分：

        節省 = 當日真實最塞時段的旅行時間
               − 建議時段的真實旅行時間平均值

    用「建議時段真實時間的平均值」而非最小值，是因為使用者只會
    從 3 個建議時段中挑一個出發，平均值才是期望節省；最小值會
    高估效益。

    Parameters
    ----------
    pred_df : pd.DataFrame
        預測檔，須含 ``date, corridor_id, time_slot_15m, p50``。
        建議時段只看 ``p50``，絕不看真實值。
    true_travel : array-like / Series / DataFrame / str
        真實旅行時間（分鐘），僅用於計分。見
        :func:`_resolve_true_travel` 接受的格式。
    top_k : int, default 3
        每組建議幾個時段；若某組時段數少於 ``top_k``，就取全部。

    Returns
    -------
    dict
        ``{"mean_savings_min": float, "effective_rate": float,
        "n_groups": int, "by_corridor": DataFrame,
        "detail": DataFrame}``。``effective_rate`` 為「建議真的比
        最塞快」（節省 > 0）的（日期、走廊）組別比例；
        ``by_corridor`` 每列一走廊，欄位為 ``corridor_id, n_days,
        mean_savings_min, effective_rate``；``detail`` 每列一組，
        欄位為 ``date, corridor_id, n_slots, recommended_slots,
        recommended_true_mean_min, worst_true_min, savings_min,
        effective``（``recommended_slots`` 為 ``time_slot_15m`` 清單）。

    Notes
    -----
    建議只能用 D-1 前可取得的預測產生，評估才能用真實值計分——
    若建議時段本身就是用真實值挑的，節省數字毫無意義。
    本函式不做「建議時段是否落在管制時段內」等可行性檢查，
    該檢查屬於呼叫端的營運規則。
    """
    if top_k is None or int(top_k) < 1:
        raise ValueError(f"top_k 須為 >= 1 的整數，收到 {top_k}")
    top_k = int(top_k)
    required = ["date", "corridor_id", "time_slot_15m", "p50"]
    missing = [c for c in required if c not in pred_df.columns]
    if missing:
        raise ValueError(f"pred_df 缺少欄位：{missing}")
    if pred_df.empty:
        raise ValueError("pred_df 不可為空")
    true_arr = _resolve_true_travel(pred_df, true_travel)

    work = pred_df[required].copy()
    work["_true"] = true_arr
    work["p50"] = pd.to_numeric(work["p50"], errors="coerce")
    work = work.dropna(subset=["p50"])
    if work.empty:
        raise ValueError("排除 p50 缺失值後沒有可用列")

    detail_rows = []
    for (date, corridor), group in work.groupby(["date", "corridor_id"], sort=True):
        ranked = group.sort_values(["p50", "time_slot_15m"]).head(top_k)
        recommended = ranked["time_slot_15m"].tolist()
        rec_true_mean = float(ranked["_true"].mean())
        worst_true = float(group["_true"].max())
        savings = worst_true - rec_true_mean
        detail_rows.append({
            "date": date,
            "corridor_id": corridor,
            "n_slots": int(len(group)),
            "recommended_slots": recommended,
            "recommended_true_mean_min": rec_true_mean,
            "worst_true_min": worst_true,
            "savings_min": float(savings),
            "effective": bool(savings > 0),
        })
    detail = pd.DataFrame(detail_rows)
    by_corridor = (detail.groupby("corridor_id")
                   .agg(n_days=("savings_min", "size"),
                        mean_savings_min=("savings_min", "mean"),
                        effective_rate=("effective", "mean"))
                   .reset_index()
                   .sort_values("corridor_id").reset_index(drop=True))
    return {
        "mean_savings_min": float(detail["savings_min"].mean()),
        "effective_rate": float(detail["effective"].mean()),
        "n_groups": int(len(detail)),
        "by_corridor": by_corridor,
        "detail": detail,
    }


def shap_summary(model, X_sample, feature_names=None,
                 dependence_feature: str | None = None) -> dict:
    """用 SHAP 解釋分類器：每特徵 mean|SHAP| 排序表與 dependence 資料。

    只回傳數字、不畫圖，畫圖留給呼叫端。

    Parameters
    ----------
    model : 樹模型（例如階段二模型 C 的 ``fit_one`` 回傳值中的
        ``"clf"``，即 ``LGBMClassifier``）
        ``shap.TreeExplainer`` 能處理的模型。
    X_sample : pd.DataFrame 或 array-like
        要解釋的樣本。抽樣邏輯由呼叫端決定（例如分層抽樣、
        每走廊抽 N 筆），請在報告中註明抽樣方式與樣本數。
    feature_names : list[str] 或 None
        特徵名稱；``X_sample`` 為 DataFrame 時可省略（取欄位名）。
    dependence_feature : str 或 None
        要回傳 dependence 資料的特徵；預設為 mean|SHAP| 最大的特徵。

    Returns
    -------
    dict
        ``{"importance": DataFrame, "dependence": DataFrame,
        "dependence_feature": str, "dependence_class": int | None,
        "n_samples": int}``。``importance`` 欄位為 ``feature,
        mean_abs_shap``，依 ``mean_abs_shap`` 遞減排序。多分類模型
        的 SHAP 值形狀為 ``(n_samples, n_features, n_classes)``，
        此時 ``mean_abs_shap`` 是對樣本與類別取平均的絕對值；
        ``dependence`` 欄位為 ``feature_value, shap_value``，多分類
        時取該特徵 mean|SHAP| 最大的類別，類別記錄在
        ``dependence_class``（二分類 / 單輸出模型為 ``None``）。
        SHAP 值是「模型輸出相對於基線的貢獻」，不是因果效應。

    Raises
    ------
    ImportError
        未安裝 shap 時拋出（本模組 import 時不要求 shap 已安裝）。
    """
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "shap_summary 需要 shap，請先安裝（專案 requirements.txt "
            "已有 shap>=0.45；venv："
            "~/workspace/highway-review/venv/bin/pip install shap）"
        ) from exc

    if isinstance(X_sample, pd.DataFrame):
        names = list(feature_names) if feature_names is not None else list(X_sample.columns)
        X_values = X_sample.to_numpy(dtype=float)
    else:
        X_values = np.asarray(X_sample, dtype=float)
        if X_values.ndim != 2:
            raise ValueError("X_sample 須為二維（n_samples, n_features）")
        if feature_names is None:
            raise ValueError("X_sample 為陣列時必須傳入 feature_names")
        names = list(feature_names)
    if X_values.shape[0] == 0:
        raise ValueError("X_sample 不可為空")
    if X_values.shape[1] != len(names):
        raise ValueError(
            f"X_sample 特徵數 {X_values.shape[1]} 與 feature_names 長度 "
            f"{len(names)} 不一致")
    if not np.all(np.isfinite(X_values)):
        raise ValueError("X_sample 含有 NaN 或 inf，請先清理再呼叫")

    explainer = shap.TreeExplainer(model)
    try:
        explanation = explainer(X_values)
        values = np.asarray(explanation.values, dtype=float)
    except Exception:
        # 舊版 shap API：shap_values 回傳 list（每類一陣列）或二維陣列。
        values = explainer.shap_values(X_values)
        if isinstance(values, list):
            values = np.stack(values, axis=-1)
        values = np.asarray(values, dtype=float)

    if values.ndim == 2:
        mean_abs = np.mean(np.abs(values), axis=0)
        dependence_class = None
    elif values.ndim == 3:
        # (n_samples, n_features, n_classes)：對樣本與類別取平均。
        mean_abs = np.mean(np.abs(values), axis=(0, 2))
        dependence_class = None  # 下方依 dependence 特徵決定
    else:
        raise ValueError(f"無法處理的 SHAP 值形狀：{values.shape}")

    order = np.argsort(-mean_abs)
    importance = pd.DataFrame({
        "feature": [names[i] for i in order],
        "mean_abs_shap": [float(mean_abs[i]) for i in order],
    }).reset_index(drop=True)

    dep_feature = dependence_feature or str(importance.iloc[0]["feature"])
    if dep_feature not in names:
        raise ValueError(f"dependence_feature {dep_feature!r} 不在 feature_names 內")
    j = names.index(dep_feature)
    if values.ndim == 2:
        dep_shap = values[:, j]
    else:
        # 多分類：取該特徵 mean|SHAP| 最大的類別的 signed SHAP 值。
        per_class = np.mean(np.abs(values[:, j, :]), axis=0)
        dependence_class = int(np.argmax(per_class))
        dep_shap = values[:, j, dependence_class]
    dependence = pd.DataFrame({
        "feature_value": X_values[:, j],
        "shap_value": dep_shap,
    })
    return {
        "importance": importance,
        "dependence": dependence,
        "dependence_feature": dep_feature,
        "dependence_class": dependence_class,
        "n_samples": int(X_values.shape[0]),
    }
