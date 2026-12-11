# -*- coding: utf-8 -*-
"""Generate a professional 1080p narrated explainer video (Traditional Chinese, Taiwan Meijia voice)
teaching the technical principles of the Highway Predict project in plain, accessible language.

Output: outputs/simple_v1/highwaypredict_tech_explainer.mp4
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "outputs" / "simple_v1" / "figures"
OUT_MP4 = ROOT / "outputs" / "simple_v1" / "highwaypredict_tech_explainer.mp4"
PREVIEW_DIR = ROOT / "outputs" / "simple_v1" / "video_frames"

W, H = 1920, 1080

# Font discovery (macOS Traditional Chinese)
FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]
FONT_PATH = next((p for p in FONT_CANDIDATES if Path(p).exists()), FONT_CANDIDATES[0])

plt.rcParams.update({
    "font.sans-serif": ["Heiti TC", "PingFang TC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "figure.dpi": 200,
})


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size=size)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        test = cur + ch
        if draw.textlength(test, font=fnt) <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def new_canvas(step_badge: str, title: str, subtitle_top: str, caption_bottom: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), "#0B1220")
    d = ImageDraw.Draw(img)
    # Subtle top accent bar
    d.rectangle([0, 0, W, 8], fill="#3B82F6")
    # Badge
    f_badge = font(26)
    bw = int(d.textlength(step_badge, font=f_badge)) + 36
    d.rounded_rectangle([80, 44, 80 + bw, 88], radius=10, fill="#1E3A8A")
    d.text((98, 52), step_badge, font=f_badge, fill="#93C5FD")
    # Title & top subtitle
    d.text((80, 108), title, font=font(52), fill="#F8FAFC")
    d.text((80, 174), subtitle_top, font=font(28), fill="#94A3B8")
    # Divider
    d.line([80, 222, W - 80, 222], fill="#1E293B", width=2)
    # Bottom subtitle bar (narration summary)
    d.rounded_rectangle([80, H - 122, W - 80, H - 36], radius=14, fill="#111C33", outline="#1E293B", width=2)
    f_cap = font(27)
    lines = wrap_text(d, caption_bottom, f_cap, W - 220)
    y0 = H - 108 if len(lines) >= 2 else H - 94
    for i, ln in enumerate(lines[:2]):
        lw = d.textlength(ln, font=f_cap)
        d.text(((W - lw) / 2, y0 + i * 36), ln, font=f_cap, fill="#E2E8F0")
    return img, d


def paste_figure_card(img: Image.Image, fig_path: Path, box: tuple[int, int, int, int]) -> None:
    """Paste a white-background chart cleanly inside a rounded card."""
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([x0, y0, x1, y1], radius=18, fill="#FFFFFF", outline="#334155", width=3)
    pad = 20
    src = Image.open(fig_path).convert("RGB")
    avail_w = (x1 - x0) - 2 * pad
    avail_h = (y1 - y0) - 2 * pad
    scale = min(avail_w / src.width, avail_h / src.height)
    nw, nh = int(src.width * scale), int(src.height * scale)
    src = src.resize((nw, nh), Image.Resampling.LANCZOS)
    px = x0 + pad + (avail_w - nw) // 2
    py = y0 + pad + (avail_h - nh) // 2
    img.paste(src, (px, py))


def draw_card(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], accent: str, heading: str, body: str, big_num: str | None = None) -> None:
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=18, fill="#111C33", outline="#1E293B", width=2)
    d.rounded_rectangle([x0, y0, x1, y0 + 8], radius=4, fill=accent)
    cur_y = y0 + 30
    if big_num:
        d.text((x0 + 32, cur_y), big_num, font=font(60), fill=accent)
        cur_y += 78
    d.text((x0 + 32, cur_y), heading, font=font(34), fill="#F8FAFC")
    cur_y += 50
    f_b = font(26)
    for ln in wrap_text(d, body, f_b, (x1 - x0) - 64):
        d.text((x0 + 32, cur_y), ln, font=f_b, fill="#CBD5E1")
        cur_y += 38


def render_tree_diagram(out_png: Path) -> None:
    """Draw a clean decision-tree branching diagram explaining LightGBM weekday vs holiday split."""
    fig, ax = plt.subplots(figsize=(11.5, 5.2), facecolor="#FFFFFF")
    ax.set_xlim(-0.2, 10.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, txt, fc, ec, tc="#0F172A", fs=12.5, fw="bold"):
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.14,rounding_size=0.15",
                           facecolor=fc, edgecolor=ec, linewidth=2.2)
        ax.add_patch(p)
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=tc, fontweight=fw)

    def arrow(x0, y0, x1, y1, lbl, lx, ly, col="#475569"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=2.2, color=col))
        ax.text(lx, ly, lbl, ha="center", va="center", fontsize=11, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="none"))

    box(5.0, 4.45, 3.8, 0.78, "第 1 層分流：今天是否放假？\n(is_day_off == 1 ?)", "#1E293B", "#0F172A", tc="#FFFFFF", fs=13)
    arrow(3.8, 4.02, 2.3, 3.18, "否（平日，約 1,600+ 天）", 2.3, 3.72, "#2563EB")
    arrow(6.2, 4.02, 7.6, 3.18, "是（週末 / 連假，2.5× 加權）", 7.7, 3.72, "#DC2626")

    box(2.3, 2.7, 3.5, 0.82, "平日通勤分支\n看「幾點幾分 + 星期幾 + 季節」", "#EFF6FF", "#2563EB", tc="#1E3A8A", fs=12)
    box(7.6, 2.7, 3.8, 0.82, "假日出遊 / 收假分支\n再問「已連放幾天？剩幾天上班？」", "#FEF2F2", "#DC2626", tc="#991B1B", fs=12)

    arrow(2.3, 2.25, 2.3, 1.35, "完全不碰連假欄位", 2.3, 1.82, "#2563EB")
    arrow(6.6, 2.25, 5.7, 1.35, "剩餘 > 0 天\n（出遊去程）", 5.55, 1.82, "#059669")
    arrow(8.6, 2.25, 9.0, 1.35, "剩餘 = 0 天 / 初六\n（收假返程）", 9.05, 1.82, "#7C3AED")

    box(2.3, 0.82, 3.4, 0.85, "輸出：平日上下班尖峰倍率\n2026 非連假 MAE 僅 5.31 分", "#DBEAFE", "#2563EB", tc="#0F172A", fs=11.5)
    box(5.7, 0.82, 2.6, 0.85, "去程南下尖峰\n（前夕與首日清晨）", "#ECFDF5", "#059669", tc="#065F46", fs=11.5)
    box(8.8, 0.82, 2.2, 0.85, "收假北返尖峰\n初六誤差僅 2.66 分", "#F5F3FF", "#7C3AED", tc="#4C1D95", fs=11.5)

    fig.tight_layout(pad=0.3)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def build_slides(tmp_dir: Path) -> list[tuple[Path, str]]:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    slides: list[tuple[Path, str]] = []

    # --- Scene 1: Cover & Problem ---
    img, d = new_canvas(
        "01 / 08  專案總覽",
        "台灣國道旅行時間預測系統 — 核心技術原理",
        "用最簡單的純因果架構，在出發前一天精準預測國道 1 / 3 / 5 全線行車時間",
        "涵蓋國道 1、3、5 號全線 314 個門架，以 2021–2025 真實資料訓練，在未見的 2026 年驗證。",
    )
    draw_card(d, (80, 270, 640, 880), "#3B82F6", "全線 314 個門架",
              "資料來自高公局 TDCS 公開交通資料，每 15 分鐘一筆，完整覆蓋國道 1 號、3 號與 5 號南北雙向。",
              big_num="314 路段")
    draw_card(d, (680, 270, 1240, 880), "#10B981", "2026 全線平均誤差",
              "在完全沒見過的 2026 年外部測試中，出發前一天事前預測平均只差 6.42 分鐘（相對誤差 4.57%）。",
              big_num="6.42 分")
    draw_card(d, (1280, 270, 1840, 880), "#F59E0B", "0 歷史表 / 17 個純原因",
              "拿掉歷史平均旅行時間與重複欄位，只用單一決策樹模型與 17 個純因果特徵，反而比複雜版更準。",
              big_num="17 特徵")
    p1 = PREVIEW_DIR / "slide_01.png"
    img.save(p1)
    slides.append((
        p1,
        "歡迎來到台灣國道旅行時間預測系統的技術原理介紹。這個專案使用高公局五年以上的真實門架資料，涵蓋國道一號、三號與五號全線三百一十四個路段，目標是在出發前一天，就能精準預測任意時段的開車時間與塞車風險。",
    ))

    # --- Scene 2: Single-Task Travel Time ---
    img, d = new_canvas(
        "02 / 08  簡化架構設計",
        "為何不預測「塞車等級」，改為直接預測「旅行時間」？",
        "把複雜的雙任務精簡成單一連續目標，消除邏輯矛盾、提升資訊解析度",
        "先預測連續的旅行時間，再用「距離 ÷ 時間」算出車速與紅黃綠燈，邏輯唯一且零矛盾。",
    )
    draw_card(d, (80, 270, 920, 880), "#EF4444", "舊做法：分類器 + 時間回歸分開做",
              "1. 塞車等級只分 0–3 四級，時速 79 與 61 都被壓成同一級，損失大量細節。\n\n2. 兩個模型各自預測，常出現「預估時間很順暢，燈號卻亮紅燈」的互相矛盾。\n\n3. 維護成本倍增，還得針對不同連假額外微調分類門檻。",
              big_num="舊架構")
    draw_card(d, (1000, 270, 1840, 880), "#10B981", "最終設計：只預測連續旅行時間",
              "1. 單一目標直接預測每 15 分鐘的實際行車分鐘數，保留最精細的連續變化。\n\n2. 車速直接由「路段距離 ÷ 預測時間」換算，紅黃綠燈再由車速對照，保證 100% 一致。\n\n3. 砍掉獨立分類器後，系統程式碼精簡超過七成，準度卻更高。",
              big_num="單一任務")
    p2 = PREVIEW_DIR / "slide_02.png"
    img.save(p2)
    slides.append((
        p2,
        "第一個關鍵設計是單一任務化。傳統做法常把塞車等級分類和旅行時間預測分開訓練，但四級燈號切得很粗，還容易出現時間很短卻亮紅燈的矛盾。我們改為只預測連續的旅行時間，再由距離除以時間直接換算車速與紅黃綠燈，架構更簡單，邏輯也完全一致。",
    ))

    # --- Scene 3: Log Congestion Ratio ---
    img, d = new_canvas(
        "03 / 08  核心技術一：目標正規化",
        "什麼是「對數壅塞倍率」？讓模型專心學塞車而非背長度",
        "把「不同路段長度」與「跨年車速基準漂移」先拆離，再讓機器學習專攻塞車倍數",
        "以過去 30 天凌晨 2–5 點的順暢時間當基準，預測「比順暢時慢了幾倍」，嚴格零洩漏。",
    )
    # Big formula card
    d.rounded_rectangle([80, 265, 1840, 445], radius=18, fill="#172554", outline="#3B82F6", width=3)
    d.text((130, 295), "核心公式（完全零洩漏，僅使用昨天以前的凌晨資料）：", font=font(28), fill="#93C5FD")
    d.text((130, 350), "預測目標  =  log( 實際旅行時間  ÷  近 30 日凌晨順暢時間 )", font=font(44), fill="#FFFFFF")

    draw_card(d, (80, 485, 640, 885), "#3B82F6", "1. 消除路段長短差異",
              "國道門架有的只有 1 公里、有的長達 15 公里。轉成倍率後，所有路段都在同一把尺上：0 代表順暢，0.7 代表塞成兩倍時間。")
    draw_card(d, (680, 485, 1240, 885), "#10B981", "2. 自動修正跨年漂移",
              "實測發現 2024 到 2026 年凌晨順暢時間微幅變快約 2.4%。用過去 30 天凌晨中位數動態校準，預測自動跟上最新路況。")
    draw_card(d, (1280, 485, 1840, 885), "#F59E0B", "3. 誤差顯著下降",
              "單單改用對數壅塞倍率，走廊誤差就再降 0.5 分鐘，全線 314 路段車速誤差更從 4.24 壓低到 3.58 km/h。")
    p3 = PREVIEW_DIR / "slide_03.png"
    img.save(p3)
    slides.append((
        p3,
        "第二個核心技術是對數壅塞倍率。每個路段長短不同，而且不同年份的順暢車速也會微幅漂移。我們不讓模型直接背分鐘數，而是先除以過去三十天凌晨兩點到五點的順暢時間，讓模型專心學習現在比順暢時慢了幾倍，誤差因此大幅下降。",
    ))

    # --- Scene 4: 17 Pure Cause Features ---
    img, d = new_canvas(
        "04 / 08  核心技術二：純因果特徵工程",
        "拿掉歷史平均表！17 欄「純原因特徵」的真實權重",
        "移除搶走 78.9% 權重的歷史同期結果與重複日照欄位，模型更透明且準度反超",
        "四大純原因：當日時段 71.9%、星期與季節 15.0%、放假預期心理 8.0%、連假與農曆日序 5.1%。",
    )
    paste_figure_card(img, FIGS / "sfig2_clean_feature_weights.png", (80, 248, 1840, 922))
    p4 = PREVIEW_DIR / "slide_04.png"
    img.save(p4)
    slides.append((
        p4,
        "第三個突破是移除歷史旅行時間特徵。歷史平均其實是過去的結果，不只夾帶跨年偏移，還會搶走近八成的權重，讓人看不出塞車的真正原因。我們把它全部拿掉，也刪除重複的日照與星期欄位，只留下十七個純原因特徵：包含當日時段、星期季節、放假預期心理，以及連假結構與農曆日序。結果拿掉歷史表之後，預測反而更準。",
    ))

    # --- Scene 5: LightGBM Decision Tree ---
    img, d = new_canvas(
        "05 / 08  演算法原理：單一 LightGBM",
        "決策樹怎麼運作？為何平日不會被「剩餘連假天數」干擾？",
        "非線性條件分流（If-Else 樹狀結構），讓同一個模型自動兼顧平日通勤與連假潮汐",
        "決策樹不是線性加權相加；平日直接走進平日分支，連假給予 2.5 倍樣本權重，無須拆分多模型。",
    )
    tree_png = tmp_dir / "tree_diag.png"
    render_tree_diagram(tree_png)
    paste_figure_card(img, tree_png, (80, 255, 1840, 918))
    p5 = PREVIEW_DIR / "slide_05.png"
    img.save(p5)
    slides.append((
        p5,
        "在演算法上，我們只使用單一的梯度提升決策樹 LightGBM。決策樹不是把所有權重直接相加，而是像流程圖一樣層層分流。平日資料在上層就會自動走進平日分支，完全不會被剩餘連假天數干擾；連假資料則走進假日分支，並搭配二點五倍樣本加權，一個模型就能同時顧好平日與連假。",
    ))

    # --- Scene 6: Conformal P90 + H-1h Ridge Nowcast ---
    img, d = new_canvas(
        "06 / 08  風險區間與出發前即時修正",
        "不只給單一數字：P90 最壞情境帶 ＋ 20 行 Ridge 即時修正",
        "實戰檢視 2026 春節國 5 北向初一至初六：事前預測貼合尖峰，初六不再誤報",
        "淺藍區間為 90% 覆蓋率風險上界；出發前 1 小時以 20 行線性回歸修正，全線誤差降至 4.15 分。",
    )
    paste_figure_card(img, FIGS / "sfig4_2026_cny_simple.png", (80, 248, 1840, 922))
    p6 = PREVIEW_DIR / "slide_06.png"
    img.save(p6)
    slides.append((
        p6,
        "為了讓預報更實用，我們加入兩個輕量級功能。第一是透過保形校準計算的 P90 風險上界，代表十次裡有九次不會比這更塞，能幫駕駛避開最壞情境。第二是出發前一小時的即時修正，只用二十行線性回歸，讀取一小時前的實際誤差來微調，就能把全線平均誤差進一步壓低到四點一五分鐘。",
    ))

    # --- Scene 7: Local Segments & Excess-Delay Reconciliation ---
    img, d = new_canvas(
        "07 / 08  任意交流道區間預測",
        "局部區間怎麼變準？314 路段模型 ＋ 超額延滯對帳",
        "固定各路段凌晨順暢時間不動，僅將「多出來的塞車延滯」按比例對齊走廊模型",
        "台北→新竹誤差由 5.9 降至 4.1 分、台中→高雄降至 4.7 分，局部區間全面超越 76 欄複雜版 V12。",
    )
    paste_figure_card(img, FIGS / "sfig5_per_corridor_and_trips.png", (80, 248, 1840, 922))
    p7 = PREVIEW_DIR / "slide_07.png"
    img.save(p7)
    slides.append((
        p7,
        "一般人開車通常只走其中一段，例如台北到新竹。我們把全線三百一十四個路段同樣用對數倍率建模，並使用超額延滯對帳：固定各路段的順暢時間不動，只把多出來的塞車延滯按比例對齊到走廊模型。這樣一來，台北到新竹的誤差從五點九分鐘降到四點一分鐘，全面超越複雜版模型。",
    ))

    # --- Scene 8: Anti-Leakage Verification & Conclusion ---
    img, d = new_canvas(
        "08 / 08  嚴格驗證與結論",
        "最簡架構，最高準度：2026 未見外部測試全面勝出",
        "嚴格時間序驗證（2021–2025 → 2026）｜未來資料擾動測試 diff = 0.0（零洩漏）",
        "17 欄純原因模型全線 MAE 6.42 分、314 路段車速 3.58 km/h，以最簡潔的結構達到最佳表現。",
    )
    paste_figure_card(img, FIGS / "sfig1_simple_vs_complex.png", (80, 248, 1840, 922))
    p8 = PREVIEW_DIR / "slide_08.png"
    img.save(p8)
    slides.append((
        p8,
        "最後，所有模型都嚴格遵守時間順序驗證：用二零二一到二零二五年訓練，在完全未見的二零二六年測試，並通過未來資料擾動檢核，確認零資料洩漏。最終這套十七欄純原因極簡架構，全線平均誤差六點四二分鐘，比一百欄四家族的複雜模型更簡單、更透明，也更準確。",
    ))

    return slides


def get_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def main() -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_dir = Path(tempfile.mkdtemp(prefix="hw_video_"))
    try:
        slides = build_slides(tmp_dir)
        seg_files: list[Path] = []
        total_sec = 0.0

        for idx, (img_path, script) in enumerate(slides, start=1):
            aiff = tmp_dir / f"voice_{idx:02d}.aiff"
            wav = tmp_dir / f"voice_{idx:02d}.wav"
            seg = tmp_dir / f"seg_{idx:02d}.mp4"

            # Synthesize natural Taiwan Mandarin voice via macOS Meijia
            subprocess.run(["say", "-v", "Meijia", "-r", "190", "-o", str(aiff), script], check=True)
            # Convert to stereo 44.1kHz WAV with 0.35s leading + 0.65s trailing silence
            subprocess.run([
                ffmpeg, "-y", "-v", "error", "-i", str(aiff),
                "-af", "adelay=350|350,apad=pad_dur=0.65",
                "-ac", "2", "-ar", "44100", str(wav),
            ], check=True)
            dur = get_duration(wav)
            total_sec += dur
            fade_out_st = max(dur - 0.35, 0.1)

            # Build 1080p H.264 segment with clean fade in/out
            subprocess.run([
                ffmpeg, "-y", "-v", "error",
                "-loop", "1", "-framerate", "30", "-i", str(img_path),
                "-i", str(wav),
                "-vf", f"fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_st:.2f}:d=0.35,format=yuv420p",
                "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-c:a", "aac", "-b:a", "192k",
                "-t", f"{dur:.2f}",
                "-shortest",
                str(seg),
            ], check=True)
            seg_files.append(seg)
            print(f"  Scene {idx:02d}/08 rendered ({dur:.1f}s)", flush=True)

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in seg_files), encoding="utf-8")

        OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            ffmpeg, "-y", "-v", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy", "-movflags", "+faststart",
            str(OUT_MP4),
        ], check=True)
        size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
        print(f"\nDONE! Saved {OUT_MP4} ({total_sec:.1f}s, {size_mb:.2f} MB)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
