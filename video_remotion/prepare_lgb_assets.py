# -*- coding: utf-8 -*-
"""Generate HsiaoChenNeural audio + synced subtitle cues for the 3-scene LightGBM Deep-Dive."""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
REM = Path(__file__).resolve().parent
AUDIO_DIR = REM / "public" / "audio"
OUT_TS = REM / "src" / "data" / "lgbData.ts"
FPS = 30

LGB_SCENES = [
    {
        "id": "lgb_01",
        "badge": "LightGBM 深度解析 1 / 3",
        "title": "決策樹怎麼「自己找切點」？什麼是 Gain 權重？",
        "phrases": [
            "很多人以為決策樹的規則是人寫死的，其實是演算法自己找出來的。",
            "看看這張二十四小時的塞車散點圖，演算法會像掃描線一樣左右試切。",
            "每切一刀，它就算出左右兩群的誤差下降了多少，這個降幅就叫做 Gain。",
            "最後自動鎖定誤差降幅最大的最佳切點，把順暢與尖峰乾淨分開。",
            "前面權重圖裡看到的百分比，就是每個特徵在所有切分中累積的 Gain 佔比。",
        ],
    },
    {
        "id": "lgb_02",
        "badge": "LightGBM 深度解析 2 / 3",
        "title": "條件分流 ＋ 葉子優先成長（Leaf-wise）",
        "phrases": [
            "接著我們同時放進兩顆球：藍球是普通週三下午三點，紅球是春節初四下午三點。",
            "頂層第一刀先問今天放假嗎，藍球滑進左邊平日分支，紅球滑進右邊連假分支。",
            "左邊的平日葉子誤差已經很小，LightGBM 就會直接停手，絕不浪費資源。",
            "但右邊的連假葉子誤差還很大，演算法會用葉子優先策略，只往最亂的那一側繼續深切，",
            "再依農曆初幾分開初四與初六，藍球輸出二十四分，紅球先粗估四十二分，兩邊完全互不干擾。",
        ],
    },
    {
        "id": "lgb_03",
        "badge": "LightGBM 深度解析 3 / 3",
        "title": "700 棵樹「小步殘差接力」＋ 防過擬合",
        "phrases": [
            "剛才紅球實際塞了六十分鐘，但第一棵樹只猜了四十二分，還少猜了十八分，這條紅柱就叫殘差。",
            "第二棵樹的考題不再是六十分，而是專門預測這條十八分的紅柱！",
            "但我們乘上零點零三的學習率，像慢慢轉水龍頭一樣每次只補一小步，避免一次衝過頭。",
            "七百棵小樹依序接力修補，總預測從四十二、五十五一路逼近到五十九點二分，紅柱幾乎歸零。",
            "最後透過限制三十一片葉子與 L1 誤差，避免曲線像右上方那樣硬背突發車禍而過擬合，在二零二六年達到最高準度。",
        ],
    },
]


def get_wav_duration(p: Path) -> float:
    with wave.open(str(p), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def main() -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    edge_tts_bin = str(ROOT / ".venv" / "bin" / "edge-tts")
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="lgb_audio_"))
    meta = []

    for sc in LGB_SCENES:
        sid = sc["id"]
        phrases = sc["phrases"]
        full_text = "".join(phrases)
        raw_mp3 = tmp_dir / f"{sid}_raw.mp3"
        wav = tmp_dir / f"{sid}.wav"
        mp3 = AUDIO_DIR / f"{sid}.mp3"

        for attempt in range(4):
            try:
                subprocess.run([
                    edge_tts_bin,
                    "--voice", "zh-TW-HsiaoChenNeural",
                    "--rate", "+2%",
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
            "-af", "adelay=250|250,apad=pad_dur=0.70",
            "-ac", "2", "-ar", "44100", str(wav),
        ], check=True)
        dur = get_wav_duration(wav)
        subprocess.run([
            ffmpeg, "-y", "-v", "error", "-i", str(wav),
            "-c:a", "libmp3lame", "-b:a", "192k", str(mp3),
        ], check=True)

        total_frames = int(round(dur * FPS))
        speak_start = int(round(0.25 * FPS))
        speak_frames = max(total_frames - int(round(0.95 * FPS)), 30)
        weights = [max(len(p), 1) for p in phrases]
        w_sum = sum(weights)
        cues = []
        cur = speak_start
        for i, (txt, w) in enumerate(zip(phrases, weights)):
            span = int(round(speak_frames * (w / w_sum)))
            end_f = cur + span if i < len(phrases) - 1 else total_frames - 8
            cues.append({"start": cur, "end": end_f, "text": txt})
            cur = end_f

        meta.append({
            "id": sid,
            "badge": sc["badge"],
            "title": sc["title"],
            "subtitle": "",
            "audio": f"audio/{sid}.mp3",
            "durationInFrames": total_frames,
            "cues": cues,
        })
        print(f"  Audio {sid}: {dur:.2f}s ({total_frames} frames)", flush=True)

    OUT_TS.write_text(
        f"export const LGB_FPS = {FPS};\n"
        f"export const LGB_SCENES = {json.dumps(meta, ensure_ascii=False, indent=2)} as const;\n",
        encoding="utf-8",
    )
    total_f = sum(m["durationInFrames"] for m in meta)
    print(f"Exported {OUT_TS} ({total_f} frames = {total_f/FPS:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
