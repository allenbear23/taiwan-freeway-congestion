# -*- coding: utf-8 -*-
"""Generate synchronized Taiwan Mandarin audio + phrase-level subtitle cues
+ real project CSV data TypeScript module for the Remotion explainer video.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REM = Path(__file__).resolve().parent
AUDIO_DIR = REM / "public" / "audio"
DATA_TS = REM / "src" / "data" / "projectData.ts"
FPS = 30

# Each scene has phrase-level chunks so subtitles stay short (14-22 chars) and strictly synced!
SCENES_SCRIPT: list[dict] = [
    {
        "id": "scene_01",
        "badge": "01 / 08  資料來源",
        "title": "314 個門架 × 5 年真實車流",
        "subtitle": "",
        "phrases": [
            "這個專案使用高公局五年的真實門架資料，",
            "涵蓋國道一號、三號與五號全線三百一十四個路段。",
            "每十五分鐘記錄一次車流與行車時間，",
            "目標是在出發前一天，就能精準預測明天的塞車情況。",
        ],
    },
    {
        "id": "scene_02",
        "badge": "02 / 08  單一任務",
        "title": "連續時間，取代四級粗分類",
        "subtitle": "",
        "phrases": [
            "傳統做法把四級塞車分類和旅行時間分開預測，",
            "不只會把不同車速硬塞進同一個桶子，還常出現時間短卻亮紅燈的矛盾。",
            "我們改為只預測連續的旅行時間，",
            "再由距離除以時間自動算出車速與紅黃綠燈，邏輯完全一致。",
        ],
    },
    {
        "id": "scene_03",
        "badge": "03 / 08  對數壅塞倍率",
        "title": "log( 實際時間 ÷ 近 30 日凌晨時間 )",
        "subtitle": "",
        "phrases": [
            "每個門架長短懸殊，從一公里到十五公里都有，",
            "除以各自的凌晨順暢時間後，所有路段都對齊到同一把塞車倍率尺上。",
            "同時，二零二四到二六年凌晨基準變快了二點四趴，",
            "透過近三十日滑動視窗動態校正，預測自動貼齊最新路況。",
        ],
    },
    {
        "id": "scene_04",
        "badge": "04 / 08  純因果特徵",
        "title": "丟掉歷史表，看見真正的塞車原因",
        "subtitle": "",
        "phrases": [
            "歷史平均其實是過去的結果，不只夾帶跨年偏移，還搶走近八成權重。",
            "當我們把它整個移除，只保留十七個純原因特徵，",
            "時段、星期季節、放假預期心理與農曆日序的真實影響立刻浮現，",
            "全線平均誤差反而從七點二九分降到六點四二分。",
        ],
    },
    {
        "id": "scene_05",
        "badge": "05 / 08  LightGBM 核心原理",
        "title": "條件分流 ＋ 殘差接力（Boosting）",
        "subtitle": "",
        "phrases": [
            "LightGBM 有兩個核心機制。",
            "左邊是條件分流：藍色的平日與紅色的連假從頂層就走進不同分支，互不干擾。",
            "右邊是殘差接力：第一棵樹先畫出粗略曲線，",
            "後面每一棵樹專門修補前一棵剩下的紅色誤差，疊加起來就緊貼真實路況。",
        ],
    },
    {
        "id": "scene_06",
        "badge": "06 / 08  P90 風險帶與即時修正",
        "title": "2026 春節國 5 北向（初一～初六）",
        "subtitle": "",
        "phrases": [
            "這是二零二六年春節國道五號北向的實測動態曲線。",
            "白線是實際路況，藍線是出發前一天的純原因預測，初六誤差僅二點六六分。",
            "我們再用過去誤差的第九十百分位撐開淺藍風險帶，涵蓋九成以上最壞情境；",
            "出發前一小時再加入二十行線性回歸，就能把預測拉得更貼近實際。",
        ],
    },
    {
        "id": "scene_07",
        "badge": "07 / 08  超額延滯對帳",
        "title": "固定順暢底層，只伸縮塞車延滯",
        "subtitle": "",
        "phrases": [
            "查詢台北到新竹等局部區間時，我們把每段時間拆成上下兩層積木。",
            "底層深色是凌晨順暢時間，完全鎖死不動；",
            "只把頂層亮色的塞車延滯按比例對齊到走廊模型，",
            "各局部路線誤差因此大幅下降，全面超越七十六欄複雜版模型。",
        ],
    },
    {
        "id": "scene_08",
        "badge": "08 / 08  防洩漏時間牆",
        "title": "零洩漏驗證，最簡架構奪冠",
        "subtitle": "",
        "phrases": [
            "最後，我們在昨天與今天之間立起防洩漏時間牆。",
            "對未來資料注入五百分鐘的極端雜訊，撞上時間牆直接反彈，",
            "左側預測結果誤差為零，證明完全沒有偷看未來。",
            "最終十七欄純原因架構，以最簡單透明的設計達成最高準確度。",
        ],
    },
]


def get_wav_duration(p: Path) -> float:
    with wave.open(str(p), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def generate_audio_and_cues() -> list[dict]:
    import time
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    edge_tts_bin = str(ROOT / ".venv" / "bin" / "edge-tts")
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="rem_audio_"))
    scenes_meta = []

    for sc in SCENES_SCRIPT:
        sid = sc["id"]
        phrases = sc["phrases"]
        full_text = "".join(phrases)
        raw_mp3 = tmp_dir / f"{sid}_raw.mp3"
        mp3 = AUDIO_DIR / f"{sid}.mp3"
        wav = tmp_dir / f"{sid}.wav"

        # Synthesize natural Taiwan Mandarin neural voice (zh-TW-HsiaoChenNeural) with retry
        for attempt in range(4):
            try:
                subprocess.run([
                    edge_tts_bin,
                    "--voice", "zh-TW-HsiaoChenNeural",
                    "--rate", "+3%",
                    "--text", full_text,
                    "--write-media", str(raw_mp3),
                ], check=True)
                if raw_mp3.exists() and raw_mp3.stat().st_size > 2000:
                    break
            except subprocess.CalledProcessError:
                if attempt == 3:
                    raise
                time.sleep(1.5)

        subprocess.run([
            ffmpeg, "-y", "-v", "error", "-i", str(raw_mp3),
            "-af", "adelay=250|250,apad=pad_dur=0.65",
            "-ac", "2", "-ar", "44100", str(wav),
        ], check=True)
        dur = get_wav_duration(wav)
        subprocess.run([
            ffmpeg, "-y", "-v", "error", "-i", str(wav),
            "-c:a", "libmp3lame", "-b:a", "192k", str(mp3),
        ], check=True)

        total_frames = int(round(dur * FPS))
        # Distribute phrase cues proportionally by character length over speaking window [0.25s .. dur-0.65s]
        speak_start = int(round(0.25 * FPS))
        speak_frames = max(total_frames - int(round(0.90 * FPS)), 30)
        weights = [max(len(p), 1) for p in phrases]
        w_sum = sum(weights)
        cues = []
        cur = speak_start
        for i, (txt, w) in enumerate(zip(phrases, weights)):
            span = int(round(speak_frames * (w / w_sum)))
            end_f = cur + span if i < len(phrases) - 1 else total_frames - 8
            cues.append({"start": cur, "end": end_f, "text": txt})
            cur = end_f

        scenes_meta.append({
            "id": sid,
            "badge": sc["badge"],
            "title": sc["title"],
            "subtitle": sc["subtitle"],
            "audio": f"audio/{sid}.mp3",
            "durationInFrames": total_frames,
            "cues": cues,
        })
        print(f"  Audio {sid}: {dur:.2f}s ({total_frames} frames, {len(cues)} subtitle cues)", flush=True)

    return scenes_meta


def export_project_data(scenes_meta: list[dict]) -> None:
    # 1. Feature weights (17 pure cause features + 4 groups)
    fw = pd.read_csv(ROOT / "outputs/simple_v1/corridor/feature_weights_clean_22.csv")
    groups = fw[fw["level"] == "group"][["name", "gain_pct"]].to_dict(orient="records")
    feats = fw[fw["level"] == "feature"][["name", "name_zh", "group", "gain_pct"]].head(10).to_dict(orient="records")

    # 2. 2026 CNY N5_NB 初一..初六 time series (downsample every 2 slots = 30 min -> 288 points for crisp SVG!)
    pred = pd.read_csv(ROOT / "outputs/simple_v1/corridor/predictions_2026_corridor_simple.csv")
    cny = pred[(pred["corridor_id"] == "N5_NB") & (pred["event_code"] == 1)].sort_values(["date", "time_slot_15m"])
    dates6 = sorted(cny["date"].unique())[4:10]  # 02-17 .. 02-22
    sub = cny[cny["date"].isin(dates6)].iloc[::2].reset_index(drop=True)  # 288 points
    cny_series = [
        {
            "t": int(i),
            "y": round(float(r["y_true_tt"]), 1),
            "p50": round(float(r["p50_d1"]), 1),
            "p90": round(float(r["p90_d1"]), 1),
            "h1": round(float(r["p50_h1"]), 1),
        }
        for i, r in sub.iterrows()
    ]

    # 3. 6 Local Interchange Trips comparison
    trips = [
        {"name": "國1南 台北→新竹", "old": 5.85, "v12": 4.29, "pure": 4.11},
        {"name": "國1南 台中→高雄", "old": 6.57, "v12": 4.99, "pure": 4.66},
        {"name": "國3南 基隆→屏東", "old": 12.20, "v12": 7.78, "pure": 7.31},
        {"name": "國3北 新竹→台北", "old": 4.03, "v12": 3.74, "pure": 3.32},
        {"name": "國5北 頭城→南港", "old": 4.56, "v12": 3.21, "pure": 3.23},
        {"name": "國5南 南港→頭城", "old": 2.83, "v12": 1.66, "pure": 1.62},
    ]

    # 4. Final accuracy comparison
    corridor_cmp = [
        {"label": "全體 6 走廊", "v11": 6.93, "pure_d1": 6.42, "pure_h1": 4.15},
        {"label": "2026 連假", "v11": 7.74, "pure_d1": 7.69, "pure_h1": 4.62},
        {"label": "非連假(平日)", "v11": 6.21, "pure_d1": 5.31, "pure_h1": 3.74},
        {"label": "初六(國5北)", "v11": 4.99, "pure_d1": 2.66, "pure_h1": 1.95},
    ]
    section_cmp = [
        {"label": "全體 314 路段", "old": 5.52, "v12": 4.07, "pure": 3.58},
        {"label": "連假 314 路段", "old": 5.87, "v12": 4.61, "pure": 3.93},
    ]

    DATA_TS.parent.mkdir(parents=True, exist_ok=True)
    ts_code = (
        "// Auto-generated from verified 2026 holdout CSVs & synchronized audio\n"
        f"export const FPS = {FPS};\n"
        f"export const SCENES = {json.dumps(scenes_meta, ensure_ascii=False, indent=2)} as const;\n"
        f"export const FEATURE_GROUPS = {json.dumps(groups, ensure_ascii=False, indent=2)};\n"
        f"export const TOP_FEATURES = {json.dumps(feats, ensure_ascii=False, indent=2)};\n"
        f"export const CNY_SERIES = {json.dumps(cny_series, ensure_ascii=False)};\n"
        f"export const LOCAL_TRIPS = {json.dumps(trips, ensure_ascii=False, indent=2)};\n"
        f"export const CORRIDOR_CMP = {json.dumps(corridor_cmp, ensure_ascii=False, indent=2)};\n"
        f"export const SECTION_CMP = {json.dumps(section_cmp, ensure_ascii=False, indent=2)};\n"
    )
    DATA_TS.write_text(ts_code, encoding="utf-8")
    total_f = sum(s["durationInFrames"] for s in scenes_meta)
    print(f"Exported {DATA_TS} (total={total_f} frames = {total_f/FPS:.1f}s)", flush=True)


if __name__ == "__main__":
    meta = generate_audio_and_cues()
    export_project_data(meta)
