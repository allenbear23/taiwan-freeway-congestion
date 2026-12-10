# -*- coding: utf-8 -*-
"""保形分位數回歸（Conformalized Quantile Regression, CQR）區間校準。

用途
----
階段二的分位數回歸器輸出 ``p50 / p90``，P90 覆蓋率目前約 0.89，未達
名義 0.90。本模組不改模型，只用一個獨立的**校準集**對預測區間做
加法修正，讓測試集上的經驗覆蓋率更接近名義水準，並同時回報區間
寬度與 Winkler score，避免「只求覆蓋率、無限加寬區間」。

方法論（請在報告中如實陳述，不要誇大保證）
--------------------------------------------
* 對校準集第 ``i`` 筆，nonconformity score 為::

      s_i = max(q_lo_i - y_i, y_i - q_hi_i)

  ``s_i <= 0`` 表示真實值落在區間內，``s_i > 0`` 表示落在區間外、
  且數值就是超出區間的距離。
* 修正量 ``q_hat`` 取校準分數在 ``ceil((n+1)(1-alpha)) / n`` 分位數
  （``method="higher"``，即取順序統計量），校準後區間為
  ``[q_lo - q_hat, q_hi + q_hat]``。
* 保形保證依賴**可交換性（exchangeability）**：校準集與測試集的
  (特徵, 真實值) 需來自同一分佈且順序可任意置換。時序交通資料
  天生不滿足這一點（連假型態逐年漂移、壅塞有自相關），因此
  **必須用「時間在前」的校準集**（例如 2024 年校準、2025 年測試），
  且結論只是「近似保證」，不是數學定理。實務上要把校準後覆蓋率
  在測試集上重算一次，並按走廊 / 壅塞等級 / 尖峰時段分層檢查
  （見 :func:`stratified_coverage`），不要只報整體數字。
* 修正量原則上不設上限，但**不要為了達標無限加寬區間**：覆蓋率
  必須與平均寬度、Winkler score 一起報（見 :func:`interval_metrics`）。
  Winkler score 同時懲罰「區間太寬」與「真實值落在區間外」，是
  判斷校準是否「划算」的依據。

防洩漏提醒（使用時務必遵守）
----------------------------
* 校準集必須與**訓練集不重疊**，且時間上**嚴格在測試集之前**
  （例如 train 2023、calibration 2024、test 2025）。校準集若混入
  訓練資料，修正量會被低估；若混入測試資料，覆蓋率就是樂觀的
  假數字。
* ``alpha`` 是呼叫端在校準前就決定的名義水準（預設 0.10，即目標
  覆蓋率 90%），不要在測試集上反覆試 alpha 直到覆蓋率好看。
* 本模組只做區間的加法平移，不碰 ``p50`` 點預測本身。

與階段二預測檔的對接
--------------------
``phase2_model.fit_one`` 輸出的預測檔欄位為 ``date, corridor_id,
time_slot_15m, y_true_class, y_pred_class, p50, p90, prob_class_0..3``，
真實旅行時間 ``travel_time_min`` 由面板接回。把 ``p50`` 當作區間
下界、``p90`` 當作區間上界餵給本模組即可（即把 ``[p50, p90]`` 視為
一個 90% 預測區間來校準；若未來改用對稱分位數區間，呼叫端改傳
對應的 ``q_lo / q_hi`` 欄位即可，函式本身不綁定欄位名）。
``stratified_coverage`` 預設就認得 ``travel_time_min / p50 / p90``
這組欄位名。

本模組只依賴 numpy / pandas，不依賴 lightgbm / shap / sklearn。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = [
    "conformalize_calibration",
    "apply_correction",
    "interval_metrics",
    "stratified_coverage",
]


def _as_float_array(values, name: str) -> np.ndarray:
    """轉成一維 float 陣列；長度為 0、含 NaN / inf 或無法轉換時報錯。"""
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 無法轉成數值陣列：{exc}") from exc
    if arr.size == 0:
        raise ValueError(f"{name} 不可為空")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 含有 NaN 或 inf，請先清理再呼叫")
    return arr


def _check_interval(qlo: np.ndarray, qhi: np.ndarray) -> None:
    if qlo.shape != qhi.shape:
        raise ValueError(
            f"q_lo 與 q_hi 長度不一致：{qlo.shape[0]} vs {qhi.shape[0]}")
    if np.any(qlo > qhi):
        raise ValueError("輸入區間已有 q_lo > q_hi，請先檢查預測區間")


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha 必須在 (0, 1) 之間，收到 {alpha}")
    return alpha


def conformalize_calibration(y_cal, qlo_cal, qhi_cal, alpha: float = 0.10) -> float:
    """由校準集算出 CQR 修正量 ``q_hat``。

    Parameters
    ----------
    y_cal : array-like
        校準集真實旅行時間（分鐘）。
    qlo_cal, qhi_cal : array-like
        校準集預測區間下界 / 上界，與 ``y_cal`` 等長。
    alpha : float, default 0.10
        名義誤覆蓋率；目標覆蓋率為 ``1 - alpha``（預設 90%）。

    Returns
    -------
    float
        修正量。校準後區間為 ``[q_lo - q_hat, q_hi + q_hat]``。
        ``q_hat`` 可為負值（校準集已過度覆蓋時會把區間略微縮小）；
        實務上若不想縮小區間，呼叫端可取 ``max(q_hat, 0.0)``，但
        必須在報告中註明。

    Notes
    -----
    分位數水準取 ``ceil((n+1)(1-alpha)) / n``（``method="higher"``）。
    在可交換性成立的前提下，此取法使測試集覆蓋率的期望值至少為
    ``1 - alpha``；時序資料僅為近似保證，見模組 docstring。
    """
    alpha = _check_alpha(alpha)
    y = _as_float_array(y_cal, "y_cal")
    qlo = _as_float_array(qlo_cal, "qlo_cal")
    qhi = _as_float_array(qhi_cal, "qhi_cal")
    if not (y.shape == qlo.shape == qhi.shape):
        raise ValueError("y_cal / qlo_cal / qhi_cal 長度不一致")
    _check_interval(qlo, qhi)

    n = y.shape[0]
    scores = np.maximum(qlo - y, y - qhi)
    level = math.ceil((n + 1) * (1.0 - alpha)) / n
    if level >= 1.0:
        # 校準集太小，分位數水準超過 1：取最大分數（最保守的修正）。
        return float(np.max(scores))
    return float(np.quantile(scores, level, method="higher"))


def apply_correction(qlo, qhi, correction: float) -> tuple[np.ndarray, np.ndarray]:
    """把修正量套用到預測區間：下界減修正量、上界加修正量。

    維持 ``q_lo <= q_hi``：若修正量為負且區間很窄、相減後下界
    超過上界，會把上界拉回等於下界（退化為一點），而不是回傳
    非法區間。

    Returns
    -------
    (qlo_corrected, qhi_corrected) : tuple[np.ndarray, np.ndarray]
    """
    qlo_arr = _as_float_array(qlo, "qlo")
    qhi_arr = _as_float_array(qhi, "qhi")
    _check_interval(qlo_arr, qhi_arr)
    correction = float(correction)
    if not math.isfinite(correction):
        raise ValueError(f"correction 必須為有限數，收到 {correction}")
    lo = qlo_arr - correction
    hi = qhi_arr + correction
    hi = np.maximum(hi, lo)
    return lo, hi


def interval_metrics(y, qlo, qhi, alpha: float = 0.10) -> dict[str, float]:
    """回報一組預測區間的覆蓋率、平均寬度與 Winkler score。

    Winkler score（``alpha`` 為名義誤覆蓋率）逐筆定義為::

        寬度                       ，若 q_lo <= y <= q_hi
        寬度 + (2/alpha)(q_lo - y) ，若 y < q_lo
        寬度 + (2/alpha)(y - q_hi) ，若 y > q_hi

    回傳的是逐筆分數的平均值，越小越好。它同時懲罰區間過寬與
    真實值落出區間，因此校準後必須與覆蓋率一起看：覆蓋率上升但
    Winkler score 大幅惡化，代表修正量買得太貴。

    Returns
    -------
    dict
        ``{"coverage": ..., "mean_width": ..., "winkler_score": ...,
        "n": ...}``；``coverage`` 為 ``q_lo <= y <= q_hi`` 的比例。
    """
    alpha = _check_alpha(alpha)
    y_arr = _as_float_array(y, "y")
    qlo_arr = _as_float_array(qlo, "qlo")
    qhi_arr = _as_float_array(qhi, "qhi")
    if not (y_arr.shape == qlo_arr.shape == qhi_arr.shape):
        raise ValueError("y / qlo / qhi 長度不一致")
    _check_interval(qlo_arr, qhi_arr)

    width = qhi_arr - qlo_arr
    covered = (y_arr >= qlo_arr) & (y_arr <= qhi_arr)
    score = width.copy()
    below = y_arr < qlo_arr
    above = y_arr > qhi_arr
    score[below] = width[below] + (2.0 / alpha) * (qlo_arr[below] - y_arr[below])
    score[above] = width[above] + (2.0 / alpha) * (y_arr[above] - qhi_arr[above])
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(width)),
        "winkler_score": float(np.mean(score)),
        "n": int(y_arr.shape[0]),
    }


def stratified_coverage(df: pd.DataFrame, group_cols,
                        y_col: str | None = None,
                        qlo_col: str | None = None,
                        qhi_col: str | None = None,
                        alpha: float = 0.10) -> pd.DataFrame:
    """按指定欄位分層，回報每層的覆蓋率、平均寬度與 Winkler score。

    Parameters
    ----------
    df : pd.DataFrame
        預測檔（校準後區間 + 真實旅行時間）。欄位預設自動認得
        ``travel_time_min``（真實值）、``p50``（下界）、``p90``（上界）；
        若使用 ``qlo / qhi / y`` 等其他欄位名，請用 ``y_col / qlo_col /
        qhi_col`` 明確指定。
    group_cols : str 或 list[str]
        分層欄位，例如 ``["corridor_id"]``、``["corridor_id",
        "y_true_class"]``，或呼叫端先衍生的尖峰旗標
        （例如由 ``time_slot_15m`` 衍生 ``is_peak`` 後傳
        ``["is_peak"]``；尖峰時段的定義由呼叫端決定，本函式不寫死）。
    alpha : float, default 0.10
        Winkler score 用的名義誤覆蓋率，須與校準時一致。

    Returns
    -------
    pd.DataFrame
        每列一層，欄位為分層欄位 + ``n, coverage, mean_width,
        winkler_score``，依分層欄位排序。樣本數過小的層（例如 n < 30）
        其覆蓋率抽樣誤差很大，解讀時請同時看 ``n``。
    """
    if isinstance(group_cols, str):
        group_cols = [group_cols]
    group_cols = list(group_cols)
    if not group_cols:
        raise ValueError("group_cols 不可為空")

    y_col = y_col or ("travel_time_min" if "travel_time_min" in df.columns else "y")
    qlo_col = qlo_col or ("qlo" if "qlo" in df.columns else "p50")
    qhi_col = qhi_col or ("qhi" if "qhi" in df.columns else "p90")
    needed = group_cols + [y_col, qlo_col, qhi_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"df 缺少欄位：{missing}（現有欄位：{list(df.columns)}）")

    work = df[needed].copy()
    work[y_col] = pd.to_numeric(work[y_col], errors="coerce")
    work[qlo_col] = pd.to_numeric(work[qlo_col], errors="coerce")
    work[qhi_col] = pd.to_numeric(work[qhi_col], errors="coerce")
    n_dropped = int(work[[y_col, qlo_col, qhi_col]].isna().any(axis=1).sum())
    work = work.dropna(subset=[y_col, qlo_col, qhi_col])
    if work.empty:
        raise ValueError("排除 y / qlo / qhi 缺失值後沒有可用列"
                         + (f"（共排除 {n_dropped} 列）" if n_dropped else ""))
    if (work[qlo_col] > work[qhi_col]).any():
        raise ValueError("輸入區間已有 q_lo > q_hi，請先檢查預測區間")

    alpha = _check_alpha(alpha)
    y_arr = work[y_col].to_numpy(dtype=float)
    qlo_arr = work[qlo_col].to_numpy(dtype=float)
    qhi_arr = work[qhi_col].to_numpy(dtype=float)
    width = qhi_arr - qlo_arr
    covered = ((y_arr >= qlo_arr) & (y_arr <= qhi_arr)).astype(float)
    score = width.copy()
    below = y_arr < qlo_arr
    above = y_arr > qhi_arr
    score[below] = width[below] + (2.0 / alpha) * (qlo_arr[below] - y_arr[below])
    score[above] = width[above] + (2.0 / alpha) * (y_arr[above] - qhi_arr[above])
    work["_covered"] = covered
    work["_width"] = width
    work["_winkler"] = score

    grouped = (work.groupby(group_cols, dropna=False)
               .agg(n=("_covered", "size"),
                    coverage=("_covered", "mean"),
                    mean_width=("_width", "mean"),
                    winkler_score=("_winkler", "mean"))
               .reset_index())
    return grouped.sort_values(group_cols).reset_index(drop=True)
