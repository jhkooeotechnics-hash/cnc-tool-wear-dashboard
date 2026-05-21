"""Generate LG Display CI-themed project presentation (10-15 slides)."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "output" / "CNC_Tool_Wear_ML_Report.pptx"

# LG Display CI palette
LG_MAGENTA = RGBColor(165, 0, 52)
LG_GRAY = RGBColor(110, 110, 110)
LG_DARK = RGBColor(51, 51, 51)
LG_LIGHT_GRAY = RGBColor(245, 245, 245)
LG_WHITE = RGBColor(255, 255, 255)
LG_MAGENTA_HEX = "#A50034"
LG_GRAY_HEX = "#6E6E6E"

# ── Slide layout grid (10" × 7.5") ──────────────────────────────
SLIDE_W = Inches(10)
SLIDE_H = Inches(7.5)
MARGIN_L = Inches(0.55)
MARGIN_R = Inches(0.55)
HEADER_H = Inches(1.0)
CONTENT_TOP = Inches(1.12)
CONTENT_H = Inches(4.95)          # main body ends ~6.07"
GLOSSARY_TOP = Inches(6.12)
GLOSSARY_H = Inches(0.88)
FOOTER_TOP = Inches(7.05)
CONTENT_W = SLIDE_W - MARGIN_L - MARGIN_R


def _load_data():
    meta = json.loads((RESULTS / "run_metadata.json").read_text(encoding="utf-8"))
    oof = pd.read_csv(RESULTS / "oof_predictions" / f"{meta['best_experiment_id']}_oof.csv")
    imp = pd.read_csv(RESULTS / "feature_importance.csv")
    exp = pd.read_csv(RESULTS / "experiment_results.csv")
    return meta, oof, imp, exp


def _chart_metrics(meta: dict) -> BytesIO:
    bm = meta["best_metrics"]
    labels = ["Macro-F1", "Recall\n(worn)", "PR-AUC", "MCC"]
    values = [bm["f1_macro_mean"], bm["recall_worn_mean"], bm["pr_auc_mean"], bm["mcc_mean"]]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    bars = ax.bar(labels, values, color=LG_MAGENTA_HEX, edgecolor="white", width=0.55)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score", fontsize=9)
    ax.set_title("Best Model — 5-Fold CV Performance", fontsize=10, color="#333333")
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    fig.patch.set_facecolor("white")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _chart_errors(oof: pd.DataFrame) -> BytesIO:
    fn = (oof["error_type"] == "FN").sum()
    fp = (oof["error_type"] == "FP").sum()
    near = ((oof["correct"] == 0) & (oof["margin"] < 0.1)).sum()
    high = ((oof["correct"] == 0) & (oof["margin"] >= 0.2)).sum()
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6))
    axes[0].bar(["FN", "FP"], [fn, fp], color=[LG_MAGENTA_HEX, LG_GRAY_HEX])
    axes[0].set_title("Error Type", fontsize=9)
    axes[0].tick_params(labelsize=8)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[1].bar(["Near\nthreshold", "High\nmargin"], [near, high], color=[LG_GRAY_HEX, LG_MAGENTA_HEX])
    axes[1].set_title("Confidence of Errors", fontsize=9)
    axes[1].tick_params(labelsize=8)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    fig.suptitle("OOF Misclassification Analysis", fontsize=10, color="#333333")
    fig.patch.set_facecolor("white")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _chart_importance(imp: pd.DataFrame) -> BytesIO:
    top = imp.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.barh(top["feature"], top["importance"], color=LG_MAGENTA_HEX)
    ax.set_xlabel("Importance", fontsize=8)
    ax.set_title("Top 8 Feature Importance", fontsize=10)
    ax.tick_params(labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.patch.set_facecolor("white")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _set_slide_bg(slide, color: RGBColor = LG_WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header_bar(slide, prs, title: str, subtitle: str = ""):
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, HEADER_H)
    bar.fill.solid()
    bar.fill.fore_color.rgb = LG_MAGENTA
    bar.line.fill.background()
    tb = slide.shapes.add_textbox(MARGIN_L, Inches(0.15), CONTENT_W, Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = LG_WHITE
    if subtitle:
        sb = slide.shapes.add_textbox(MARGIN_L, Inches(0.58), CONTENT_W, Inches(0.32))
        sp = sb.text_frame.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(11)
        sp.font.color.rgb = LG_WHITE


def _add_content_panel(slide):
    """Light panel to visually bound main content area."""
    panel = slide.shapes.add_shape(
        1, MARGIN_L, CONTENT_TOP, CONTENT_W, CONTENT_H,
    )
    panel.fill.solid()
    panel.fill.fore_color.rgb = LG_LIGHT_GRAY
    panel.line.color.rgb = RGBColor(220, 220, 220)
    panel.line.width = Pt(0.5)


def _add_bullets(slide, left, top, width, height, items, font_size=14, color=LG_DARK, line_spacing=6):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Pt(4)
    tf.margin_top = Pt(2)
    for i, item in enumerate(items):
        if not item:
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = ""
            p.space_after = Pt(2)
            continue
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(line_spacing)
        if item.startswith("  ") or item.startswith("\t"):
            p.level = 1
            p.font.size = Pt(max(font_size - 1, 11))


def _add_glossary(slide, prs, terms: list[str]):
    """Technical term footnotes at bottom of slide."""
    if not terms:
        return
    line = slide.shapes.add_shape(1, MARGIN_L, GLOSSARY_TOP - Inches(0.04), CONTENT_W, Pt(0.75))
    line.fill.solid()
    line.fill.fore_color.rgb = LG_MAGENTA
    line.line.fill.background()

    box = slide.shapes.add_textbox(MARGIN_L, GLOSSARY_TOP, CONTENT_W, GLOSSARY_H)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Pt(2)
    label = tf.paragraphs[0]
    label.text = "※ 용어 설명"
    label.font.size = Pt(7)
    label.font.bold = True
    label.font.color.rgb = LG_MAGENTA
    label.space_after = Pt(2)

    body = tf.add_paragraph()
    body.text = "  |  ".join(terms)
    body.font.size = Pt(7)
    body.font.color.rgb = LG_GRAY
    body.line_spacing = Pt(9)


def _add_page_footer(slide, prs, page_num: int, total: int):
    fb = slide.shapes.add_textbox(MARGIN_L, FOOTER_TOP, CONTENT_W, Inches(0.28))
    p = fb.text_frame.paragraphs[0]
    p.text = f"LG Display CI Theme  |  CNC Tool Wear ML Project  |  {page_num} / {total}"
    p.font.size = Pt(8)
    p.font.color.rgb = LG_GRAY
    p.alignment = PP_ALIGN.RIGHT


def _style_table(table, header_col0: bool = True):
    for r in range(len(table.rows)):
        for c in range(len(table.columns)):
            cell = table.cell(r, c)
            tf = cell.text_frame
            tf.margin_left = Pt(4)
            tf.margin_top = Pt(3)
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            for para in tf.paragraphs:
                para.font.size = Pt(11)
                if c == 0 and header_col0:
                    para.font.bold = True
                    para.font.color.rgb = LG_MAGENTA
                else:
                    para.font.color.rgb = LG_DARK


def build_presentation():
    meta, oof, imp, exp = _load_data()
    bm = meta["best_metrics"]
    best_id = meta["best_experiment_id"]
    total_slides = 12

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    slide_num = 0

    def finish(slide, glossary: list[str]):
        nonlocal slide_num
        slide_num += 1
        _add_glossary(slide, prs, glossary)
        _add_page_footer(slide, prs, slide_num, total_slides)

    # ── Slide 1: Title ───────────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    banner = s.shapes.add_shape(1, 0, Inches(2.35), SLIDE_W, Inches(2.5))
    banner.fill.solid()
    banner.fill.fore_color.rgb = LG_MAGENTA
    banner.line.fill.background()

    t1 = s.shapes.add_textbox(MARGIN_L, Inches(2.65), CONTENT_W, Inches(0.9))
    p = t1.text_frame.paragraphs[0]
    p.text = "CNC 공구 마모 예측 ML 프로젝트"
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = LG_WHITE

    t2 = s.shapes.add_textbox(MARGIN_L, Inches(3.55), CONTENT_W, Inches(0.45))
    t2.text_frame.paragraphs[0].text = "University of Michigan SMART Lab Dataset"
    t2.text_frame.paragraphs[0].font.size = Pt(15)
    t2.text_frame.paragraphs[0].font.color.rgb = LG_WHITE

    t3 = s.shapes.add_textbox(MARGIN_L, Inches(5.15), CONTENT_W, Inches(0.4))
    t3.text_frame.paragraphs[0].text = "Machine Learning Experiment & Evaluation Report"
    t3.text_frame.paragraphs[0].font.size = Pt(13)
    t3.text_frame.paragraphs[0].font.color.rgb = LG_GRAY

    finish(s, [
        "CNC: Computer Numerical Control, 컴퓨터 수치 제어 공작기계",
        "PdM: Predictive Maintenance, 예지보전 — 고장 전 상태를 예측해 사전 정비",
        "SMART Lab: Michigan대 제조·자동화 연구 테스트베드",
    ])

    # ── Slide 2: Agenda ──────────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "Agenda")
    _add_content_panel(s)
    _add_bullets(s, Inches(0.75), Inches(1.28), Inches(8.7), CONTENT_H, [
        "01  데이터셋 소개 — 무엇을 예측하는가",
        "02  실험 방법론 — 교차검증 & 비교 실험 설계",
        "03  Best Model 세팅 & 성능",
        "04  변수 중요도 & 핵심 입력",
        "05  오분류 케이스 분석",
        "06  소감 & 향후 고도화 방향",
    ], font_size=18, line_spacing=14)
    finish(s, [
        "ML: Machine Learning, 기계학습",
        "CV: Cross-Validation, 교차검증 — 데이터를 나눠 모델 성능을 반복 측정하는 방법",
    ])

    # ── Slide 3: Dataset ─────────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "01  데이터셋 소개", "CNC Mill Tool Wear — University of Michigan SMART Lab")
    _add_content_panel(s)
    _add_bullets(s, Inches(0.75), Inches(1.25), Inches(8.7), CONTENT_H, [
        "출처: Kaggle — shasun/tool-wear-detection-in-cnc-mill (CC0)",
        "환경: CNC 밀링 머신에서 왁스 블록 가공, 100ms 간격 센서 수집",
        "관측: 18개 실험 × 시계열 센서 row (총 25,286 rows)",
        "입력: X/Y/Z/Spindle 모터 46개 센서 + 가공 공정 정보",
        "출력: tool_condition — unworn(정상 공구) vs worn(마모 공구)",
        "메타: feedrate(이송속도), clamp_pressure(클램핑 압력)",
        "",
        "▶ 예측 목표: 가공 중 센서 신호만으로 공구 마모 여부를 실시간 분류",
        "▶ 활용: 예지보전 — 공구 교체 시점 선제 판단, 불량 가공 예방",
    ], font_size=14, line_spacing=5)
    finish(s, [
        "Feature(피처): 모델 입력 변수",
        "Target(타깃): 모델이 예측해야 하는 정답 라벨",
        "feedrate: 이송속도 — 공구가 workpiece를 따라 이동하는 속도(mm/s)",
        "clamp_pressure: 클램핑 압력 — 바이스가 공작물을 고정하는 압력(bar)",
        "Spindle: 스핀들 — 절삭 공구를 회전·구동하는 축",
    ])

    # ── Slide 4: Data structure ────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "01  데이터 구조", "18 Experiments  |  25,286 Sensor Rows")
    _add_content_panel(s)

    tbl_w = Inches(4.0)
    tbl_h = Inches(3.6)
    tbl_top = Inches(1.35)
    table = s.shapes.add_table(5, 2, Inches(0.75), tbl_top, tbl_w, tbl_h).table
    rows_data = [
        ("실험 수", "18 (unworn 8 / worn 10)"),
        ("센서 컬럼", "46 numeric + Machining_Process"),
        ("샘플링", "100 ms (10 Hz)"),
        ("공정 단계", "Layer 1~3 Up/Down, Prep, Repositioning"),
        ("라벨", "experiment 단위 worn / unworn"),
    ]
    for r, (k, v) in enumerate(rows_data):
        table.cell(r, 0).text = k
        table.cell(r, 1).text = v
    _style_table(table)

    _add_bullets(s, Inches(5.1), tbl_top, Inches(4.35), tbl_h, [
        "파일 구성",
        "  • train.csv — 실험별 메타데이터",
        "  • experiment_01~18.csv — 시계열 센서",
        "",
        "주의사항",
        "  • 동일 experiment의 row는",
        "    독립 샘플이 아님",
        "  • Group CV 필수",
    ], font_size=13, line_spacing=4)

    finish(s, [
        "Experiment: 동일 조건에서 1회 수행된 가공 실험 단위(총 18개)",
        "Row: 시계열 센서 1행(100ms 시점 1개 관측)",
        "Machining_Process: 가공 공정 단계(Prep, Layer Up/Down, Repositioning 등)",
        "Group CV: 동일 experiment가 train/test에 동시에 들어가지 않도록 묶어 분할하는 교차검증",
    ])

    # ── Slide 5: Methodology ─────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "02  실험 방법론")
    _add_content_panel(s)
    _add_bullets(s, Inches(0.75), Inches(1.25), Inches(8.7), CONTENT_H, [
        "교차검증: StratifiedGroupKFold (5-fold, groups=experiment_id)",
        "  → 데이터 누수 방지, 클래스 비율 유지",
        "평가 지표: Macro-F1, Recall(worn), PR-AUC, MCC",
        "통계검증: Wilcoxon, McNemar, Bootstrap 95% CI",
        "",
        "비교 실험 축",
        "  • 전처리: 공정 필터 / invalid 센서 제거 / 이상치(IQR) / 스케일링",
        "  • 샘플링: balanced, SMOTE, BorderlineSMOTE, SMOTETomek",
        "  • 모델: Logistic, RandomForest, LightGBM, XGBoost, HistGBM",
        "",
        f"총 {meta['n_experiments']}개 실험 — Baseline → Sampling → Tuning",
    ], font_size=13, line_spacing=4)
    finish(s, [
        "StratifiedGroupKFold: 클래스 비율을 유지하면서 experiment 단위로 5-fold 분할",
        "OOF(Out-of-Fold): 각 fold에서 test로 쓰인 데이터에 대한 예측 — 전체 데이터 커버",
        "Macro-F1: 클래스별 F1-score의 산술평균",
        "PR-AUC: Precision-Recall 곡선 아래 면적 — 불균형 데이터 평가에 유리",
        "MCC: Matthews Correlation Coefficient, 우연 적중을 보정한 상관계수",
        "SMOTE: Synthetic Minority Over-sampling — 소수 클래스 합성 샘플 생성",
        "IQR: Interquartile Range, 사분위 범위 기반 이상치 처리",
        "Wilcoxon / McNemar: 두 모델 성능 차이의 통계적 유의성 검정",
    ])

    # ── Slide 6: Best setup ────────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "03  Best Model 세팅", best_id)
    _add_content_panel(s)

    setup = s.shapes.add_table(7, 2, Inches(0.75), Inches(1.35), Inches(5.2), Inches(3.8)).table
    setup_data = [
        ("Model", bm["model_name"].upper()),
        ("공정 필터", "active_only — Layer 1~3 가공 구간"),
        ("Invalid 필터", "moderate — feed=50, X=198 제거"),
        ("이상치 처리", bm["outlier_method"]),
        ("스케일링", bm["scaling"]),
        ("피처", "extended + tracking error + one-hot"),
        ("샘플링", bm["sampling"]),
    ]
    for r, (k, v) in enumerate(setup_data):
        setup.cell(r, 0).text = k
        setup.cell(r, 1).text = v
    _style_table(setup)

    _add_bullets(s, Inches(6.2), Inches(1.35), Inches(3.25), Inches(3.8), [
        "핵심 특징",
        "",
        "✓ Active machining만 사용",
        "✓ Invalid 센서 구간 제거",
        "✓ SMOTETomek으로",
        "  클래스 균형 + 노이즈 정리",
        "✓ LightGBM tree ensemble",
    ], font_size=13, line_spacing=5)

    finish(s, [
        "LightGBM: Light Gradient Boosting Machine — 빠른 gradient boosting 트리 모델",
        "active_only: Layer 1~3 Up/Down 가공 구간만 사용(Prep·이동 구간 제외)",
        "tracking error: 명령값(Command) − 실측값(Actual) — follow accuracy 저하 신호",
        "one-hot: 범주형 변수(공정명)를 0/1 더미 변수로 변환",
        "SMOTETomek: SMOTE oversampling 후 Tomek links로 경계 노이즈 샘플 제거",
        "RobustScaler(robust): 중앙값·IQR 기반 스케일링 — 이상치에 강건",
    ])

    # ── Slide 7: Best metrics ──────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "03  Best Model 성능")
    _add_content_panel(s)

    chart_w = Inches(5.0)
    s.shapes.add_picture(_chart_metrics(meta), Inches(0.75), Inches(1.35), width=chart_w)

    _add_bullets(s, Inches(6.0), Inches(1.35), Inches(3.45), Inches(3.6), [
        "5-Fold CV 결과",
        f"  Macro-F1: {bm['f1_macro_mean']:.4f} ± {bm['f1_macro_std']:.4f}",
        f"  Recall(worn): {bm['recall_worn_mean']:.4f}",
        f"  PR-AUC: {bm['pr_auc_mean']:.4f}",
        f"  MCC: {bm['mcc_mean']:.4f}",
        f"  Accuracy(OOF): {bm['accuracy']:.4f}",
        "",
        "Wilcoxon 171쌍 비교",
        "  유의미한 차이 0쌍",
        "  → 모델·샘플링 간 차이 미미",
    ], font_size=12, line_spacing=4)

    finish(s, [
        "Recall(worn): 실제 worn 중 모델이 worn으로 맞춘 비율 — 미검출(FN) 방지에 중요",
        "Accuracy: 전체 정답 비율 — 불균형 시 참고용",
        "Bootstrap 95% CI: 재추출 반복으로 성능 신뢰구간 추정",
        "5-Fold CV: 데이터를 5등분해 5번 학습·검증 후 평균",
    ])

    # ── Slide 8: Feature importance ────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "04  변수 중요도", "Best Model — LightGBM")
    _add_content_panel(s)

    s.shapes.add_picture(_chart_importance(imp), Inches(0.75), Inches(1.35), width=chart_w)
    top3 = imp.head(3)["feature"].tolist()

    _add_bullets(s, Inches(6.0), Inches(1.35), Inches(3.45), Inches(3.8), [
        "Top 3 변수",
        f"  1. {top3[0]}",
        f"  2. {top3[1]}",
        f"  3. {top3[2]}",
        "",
        "해석",
        "  • Z축·Spindle 위치/전압이",
        "    공구 상태보다 공정 단계",
        "    정보를 많이 반영",
        "  • Tracking error도 상위 기여",
        "",
        "→ 공정별 sub-model 고도화",
    ], font_size=12, line_spacing=4)

    finish(s, [
        "Feature Importance: 모델 예측에 기여한 입력 변수의 상대적 중요도",
        "Z1_ActualPosition: Z축 실측 위치(mm)",
        "S1_ActualPosition: Spindle(주축) 실측 위치",
        "X1_DCBusVoltage: X축 모터 DC 버스 전압",
        "sub-model: 공정(Layer)별로 별도 모델을 학습하는 전략",
    ])

    # ── Slide 9: Error overview ────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "05  오분류 개요")
    _add_content_panel(s)

    total_err = (oof["correct"] == 0).sum()
    s.shapes.add_picture(_chart_errors(oof), Inches(0.75), Inches(1.35), width=Inches(5.3))

    _add_bullets(s, Inches(6.25), Inches(1.35), Inches(3.2), Inches(3.8), [
        f"OOF 총 row: {len(oof):,}",
        f"오분류: {total_err:,} ({total_err/len(oof)*100:.1f}%)",
        "",
        "FN 136건 — worn 미검출",
        "FP 180건 — 과잉 경보",
        "",
        "Near-threshold: 19건",
        "  → threshold 조정 효과 제한",
        "",
        "High-margin: 278건",
        "  → 구조적 개선 필요",
    ], font_size=12, line_spacing=4)

    finish(s, [
        "FN(False Negative): 실제 worn인데 unworn으로 예측 — 미검출, 위험도 높음",
        "FP(False Positive): 실제 unworn인데 worn으로 예측 — 과잉 경보",
        "Near-threshold: 예측 확률이 0.5 임계값에 근접한 오분류",
        "High-margin: 모델이 높은 확신을 보였지만 틀린 오분류",
        "Threshold: worn/unworn 분류 기준 확률(기본 0.5)",
    ])

    # ── Slide 10: Error cases ──────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "05  대표 오분류 케이스")
    _add_content_panel(s)

    fn_proc = oof[oof["error_type"] == "FN"]["Machining_Process"].value_counts().head(3)
    fp_proc = oof[oof["error_type"] == "FP"]["Machining_Process"].value_counts().head(3)
    high = oof[(oof["correct"] == 0) & (oof["margin"] >= 0.2)].head(1)

    case_lines = [
        "Case 1 — High-margin FP (확신했지만 틀림)",
        f"  Exp {int(high.iloc[0]['experiment_id'])} | {high.iloc[0]['Machining_Process']}",
        f"  true=unworn | prob_worn={high.iloc[0]['prob_worn']:.3f}",
        "  → 정상 공구를 worn으로 강하게 예측",
        "",
        "Case 2 — FN 다발 공정",
    ]
    for proc, cnt in fn_proc.items():
        case_lines.append(f"  • {proc}: {cnt}건")
    case_lines += ["", "Case 3 — FP 다발 공정"]
    for proc, cnt in fp_proc.items():
        case_lines.append(f"  • {proc}: {cnt}건")
    case_lines += [
        "",
        "원인 가설",
        "  • feedrate/clamp_pressure confounding",
        "  • 공정 전환·idle 구간 신호 혼입",
        "  • experiment 내 row 상관 구조",
    ]
    _add_bullets(s, Inches(0.75), Inches(1.25), Inches(8.7), CONTENT_H, case_lines, font_size=13, line_spacing=3)

    finish(s, [
        "confounding(교란): 공구 상태와 무관한 변수(feedrate 등)가 결과에 함께 영향을 주는 현상",
        "idle 구간: 실제 절산이 이루어지지 않는 Prep·Repositioning 구간",
        "prob_worn: 모델이 해당 row를 worn일 확률로 출력한 값(0~1)",
        "Layer 1 Up/Down: S자 형상 가공의 1번째 레이어 상·하향 절삭 공정",
    ])

    # ── Slide 11: Reflection ───────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "06  소감")
    _add_content_panel(s)

    quote_box = s.shapes.add_shape(1, Inches(0.75), Inches(1.35), Inches(8.5), Inches(1.85))
    quote_box.fill.solid()
    quote_box.fill.fore_color.rgb = LG_WHITE
    quote_box.line.color.rgb = LG_MAGENTA
    quote_box.line.width = Pt(1.5)

    qt = s.shapes.add_textbox(Inches(0.95), Inches(1.65), Inches(8.1), Inches(1.35))
    qp = qt.text_frame.paragraphs[0]
    qp.text = (
        "“높은 accuracy 숫자 뒤에 experiment 단위 일반화와 "
        "confounding 문제가 숨어 있다는 것을, Group CV와 오분류 분석을 통해 직접 확인할 수 있었다.”"
    )
    qp.font.size = Pt(17)
    qp.font.italic = True
    qp.font.color.rgb = LG_DARK
    qp.alignment = PP_ALIGN.CENTER
    qt.text_frame.word_wrap = True

    _add_bullets(s, Inches(0.85), Inches(3.45), Inches(8.3), Inches(2.4), [
        "학습 포인트",
        "  • 평가 설계(Group CV)가 모델 선택보다 먼저",
        "  • 변수 중요도 ≠ 인과 — confounder 주의",
        "  • High-margin error는 threshold가 아닌 architecture 문제",
    ], font_size=14, line_spacing=6)

    finish(s, [
        "일반화(Generalization): 학습에 없던 새 데이터에도 잘 작동하는 능력",
        "인과(Causation): 변수가 결과에 직접 영향을 주는 관계 — 상관과 다름",
        "architecture: 모델·피처·전처리를 포함한 전체 예측 구조",
    ])

    # ── Slide 12: Next steps ───────────────────────────────────────
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s)
    _add_header_bar(s, prs, "06  향후 고도화 방향")
    _add_content_panel(s)
    _add_bullets(s, Inches(0.75), Inches(1.25), Inches(8.7), CONTENT_H, [
        "Track A — Experiment-level CV로 진짜 일반화 성능 검증",
        "Track B — 공정별 sub-model + 공정 hard filter (FP/FN 감소)",
        "Track C — Experiment-level stacking + 1D-CNN 시계열 baseline",
        "Track D — visual inspection 교차검증으로 라벨 품질 확인",
        "",
        "Streamlit Dashboard",
        "  실험 결과 / 변수 분석 / 오분류 / 고도화 계획",
        "",
        "Thank You",
    ], font_size=15, line_spacing=8)
    finish(s, [
        "Experiment-level CV: 18개 experiment 각각을 1개 샘플로 보는 교차검증",
        "stacking: 여러 모델 예측을 입력으로 하는 2단계 앙상블",
        "1D-CNN: 1차원 시계열 센서 데이터에 적용하는 Convolution Neural Network",
        "visual inspection: 육안 품질 검사 결과(passed_visual_inspection)",
    ])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT))
    print(f"Saved: {OUTPUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
