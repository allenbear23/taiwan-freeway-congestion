# -*- coding: utf-8 -*-
"""Generate a minimalist, light-toned 16:9 PowerPoint presentation (.pptx):
  - Strictly <= 3 muted, low-saturation colors:
      1. Warm muted paper background: #F4F2EC
      2. Muted charcoal ink:          #2C3038
      3. Desaturated slate-blue:      #4E6A78
  - Songti TC (宋體) throughout
  - Zero redundant subtitles, maximum font sizes, minimal text, generous whitespace.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "outputs" / "simple_v1" / "figures"
OUT_PPTX = ROOT / "Taiwan_Freeway_Final_Presentation.pptx"

# Strictly 3 muted, low-saturation colors
C_BG = RGBColor(0xF4, 0xF2, 0xEC)      # 1. Warm muted off-white paper
C_INK = RGBColor(0x2C, 0x30, 0x38)     # 2. Muted charcoal ink
C_ACCENT = RGBColor(0x4E, 0x6A, 0x78)  # 3. Low-saturation slate-blue

FONT_SONG = "Songti TC"


def set_bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = C_BG


def add_line(slide, x: float, y: float, w: float, h: float = 0.025) -> None:
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = C_ACCENT
    shp.line.fill.background()


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    size: int,
    color: RGBColor = C_INK,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing: float = 1.25,
) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.04)

    for idx, para_str in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = para_str
        run.font.name = FONT_SONG
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color


def add_header(slide, title: str, page_num: int, total_pages: int) -> None:
    add_text(slide, title, 0.85, 0.55, 10.8, 0.9, size=42, color=C_INK, bold=True)
    add_text(
        slide,
        f"{page_num:02d} / {total_pages:02d}",
        11.6,
        0.72,
        1.0,
        0.5,
        size=18,
        color=C_ACCENT,
        align=PP_ALIGN.RIGHT,
    )
    add_line(slide, 0.85, 1.48, 11.63, 0.025)


def add_fitted_image(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    cx = x + (max_w - w) / 2
    cy = y + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 10

    # --- Slide 1: Cover (Zero subtitle clutter) ---
    s1 = prs.slides.add_slide(blank)
    set_bg(s1)
    add_line(s1, 1.1, 2.35, 1.6, 0.05)
    add_text(s1, "台灣國道旅行時間預測", 1.1, 2.65, 11.2, 1.4, size=60, color=C_INK, bold=True)
    add_text(s1, "17 欄純因果極簡架構", 1.1, 4.15, 11.2, 0.8, size=34, color=C_ACCENT)
    add_text(s1, "資料科學期末專題", 1.1, 6.25, 11.2, 0.5, size=22, color=C_INK)

    # --- Slide 2: Data Scale (3 giant numbers) ---
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "六年高公局實測資料", 2, total)
    metrics = [
        ("5,713 萬", "筆路段觀測"),
        ("314", "個 eTag 門架"),
        ("6 條", "國 1／3／5 走廊"),
    ]
    for i, (big, lbl) in enumerate(metrics):
        bx = 0.85 + i * 4.0
        add_text(s2, big, bx, 2.55, 3.6, 1.3, size=66, color=C_ACCENT, bold=True, align=PP_ALIGN.CENTER)
        add_line(s2, bx + 1.0, 4.05, 1.6, 0.025)
        add_text(s2, lbl, bx, 4.35, 3.6, 0.8, size=30, color=C_INK, align=PP_ALIGN.CENTER)
    add_text(s2, "2021–2025 訓練  →  2026 嚴格未見測試", 0.85, 6.05, 11.63, 0.7, size=28, color=C_ACCENT, align=PP_ALIGN.CENTER)

    # --- Slide 3: Single-Task Simplification ---
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "只預測連續旅行時間", 3, total)
    # Left: Old
    add_text(s3, "舊架構", 1.0, 2.25, 4.8, 0.7, size=32, color=C_ACCENT, bold=True)
    add_text(s3, "4 級分類 ＋ 時間回歸\n\n細節流失\n預測容易矛盾", 1.0, 3.15, 4.8, 3.0, size=30, color=C_INK, line_spacing=1.4)
    # Divider vertical
    add_line(s3, 6.55, 2.25, 0.025, 4.2)
    # Right: New
    add_text(s3, "新架構", 7.2, 2.25, 5.2, 0.7, size=32, color=C_ACCENT, bold=True)
    add_text(s3, "單一連續旅行時間\n\n距離 ÷ 時間 ＝ 車速\n自動對應燈號、零矛盾", 7.2, 3.15, 5.2, 3.0, size=30, color=C_INK, bold=True, line_spacing=1.4)

    # --- Slide 4: Core Math (Log Congestion Ratio) ---
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "對數壅塞倍率", 4, total)
    add_text(
        s4,
        "log( 實際時間 ÷ 近 30 日凌晨順暢時間 )",
        0.85,
        2.55,
        11.63,
        1.2,
        size=44,
        color=C_ACCENT,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_line(s4, 3.6, 3.95, 6.1, 0.025)
    add_text(
        s4,
        "統一 1 至 15 公里路段尺度\n自動抵消跨年基準漂移（-2.4%）",
        0.85,
        4.45,
        11.63,
        1.8,
        size=32,
        color=C_INK,
        align=PP_ALIGN.CENTER,
        line_spacing=1.55,
    )

    # --- Slide 5: 17 Pure-Cause Feature Weights ---
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "移除歷史表後的 17 項純原因", 5, total)
    add_fitted_image(s5, FIGS / "sfig2_clean_feature_weights.png", 0.75, 1.72, 11.83, 5.35)

    # --- Slide 6: Rain Non-Linear Finding ---
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "降雨的非線性臨界反轉", 6, total)
    add_fitted_image(s6, FIGS / "sfig8_rain_mediation_proof.png", 0.75, 1.72, 11.83, 5.35)

    # --- Slide 7: 2026 CNY Case Study ---
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "2026 春節國 5 北向實測", 7, total)
    add_fitted_image(s7, FIGS / "sfig4_2026_cny_simple.png", 0.75, 1.72, 11.83, 5.35)

    # --- Slide 8: SHAP Waterfall ---
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "初四與初六歸因拆解", 8, total)
    add_fitted_image(s8, FIGS / "sfig7_shap_case_waterfall.png", 0.75, 1.72, 11.83, 5.35)

    # --- Slide 9: 2026 Final Accuracy ---
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    add_header(s9, "2026 外部測試結果", 9, total)
    res = [
        ("6.42 分", "全線事前誤差\n（勝 V11 6.93 分）"),
        ("4.15 分", "出發前 1h 修正\n（20 行 Ridge）"),
        ("3.58 km/h", "314 路段車速\n（勝 V12 4.07）"),
    ]
    for i, (big, lbl) in enumerate(res):
        bx = 0.85 + i * 4.0
        add_text(s9, big, bx, 2.25, 3.6, 1.2, size=58, color=C_ACCENT, bold=True, align=PP_ALIGN.CENTER)
        add_line(s9, bx + 1.0, 3.6, 1.6, 0.025)
        add_text(s9, lbl, bx, 3.9, 3.6, 1.3, size=26, color=C_INK, align=PP_ALIGN.CENTER, line_spacing=1.35)
    add_text(
        s9,
        "台北→新竹 H-1h 2.40 分　｜　防洩漏檢核 diff = 0.0",
        0.85,
        5.95,
        11.63,
        0.7,
        size=28,
        color=C_ACCENT,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    # --- Slide 10: Conclusion ---
    s10 = prs.slides.add_slide(blank)
    set_bg(s10)
    add_header(s10, "結論", 10, total)
    add_text(
        s10,
        "一、17 欄純原因，反超百欄複雜模型\n\n二、零歷史表、零資料洩漏、完全可解釋\n\n三、支援 2027 任意日期即時預測",
        1.1,
        2.35,
        11.2,
        4.2,
        size=36,
        color=C_INK,
        bold=True,
        line_spacing=1.35,
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
