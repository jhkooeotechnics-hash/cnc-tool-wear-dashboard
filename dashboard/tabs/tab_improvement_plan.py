"""Tab 4: Model improvement roadmap driven by experiment & error analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils.data_loader import (
    load_best_oof,
    load_bootstrap_ci,
    load_experiment_results,
    load_feature_importance,
    load_run_metadata,
    load_statistical_comparisons,
)


def _error_breakdown(oof: pd.DataFrame) -> dict:
    errors = oof[oof["correct"] == 0]
    return {
        "total_errors": len(errors),
        "fn": int((oof["error_type"] == "FN").sum()),
        "fp": int((oof["error_type"] == "FP").sum()),
        "near_threshold": int(((oof["correct"] == 0) & (oof["margin"] < 0.1)).sum()),
        "high_margin": int(((oof["correct"] == 0) & (oof["margin"] >= 0.2)).sum()),
        "oof_rows": len(oof),
        "accuracy": float(oof["correct"].mean()),
    }


def _build_roadmap_table() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "priority": 1,
            "track": "A",
            "action": "Experiment-level CV (18 samples)",
            "goal": "row-level F1 과대평가 여부 검증",
            "status": "planned",
            "effort": "중",
        },
        {
            "priority": 2,
            "track": "A",
            "action": "feedrate stratified Group CV",
            "goal": "confounder 통제 후 일반화 성능 재측정",
            "status": "planned",
            "effort": "중",
        },
        {
            "priority": 3,
            "track": "B",
            "action": "공정별 sub-model (Layer 1/2/3)",
            "goal": "high-margin FP/FN 감소",
            "status": "planned",
            "effort": "중",
        },
        {
            "priority": 4,
            "track": "B",
            "action": "공정 hard filter + 공정별 threshold",
            "goal": "Prep/Repositioning 오탐 억제",
            "status": "planned",
            "effort": "하",
        },
        {
            "priority": 5,
            "track": "C",
            "action": "Experiment-level stacking",
            "goal": "row-level + exp-level ensemble",
            "status": "planned",
            "effort": "중",
        },
        {
            "priority": 6,
            "track": "C",
            "action": "Tracking error 피처 강화",
            "goal": "Z/S spindle follow accuracy 신호 활용",
            "status": "planned",
            "effort": "하",
        },
        {
            "priority": 7,
            "track": "C",
            "action": "1D-CNN / LSTM baseline",
            "goal": "시계열 원본 정보 활용",
            "status": "planned",
            "effort": "상",
        },
        {
            "priority": 8,
            "track": "D",
            "action": "라벨 품질 교차검증",
            "goal": "visual inspection vs tool_condition 불일치 조사",
            "status": "planned",
            "effort": "하",
        },
        {
            "priority": 9,
            "track": "D",
            "action": "Label smoothing / robust loss",
            "goal": "라벨 노이즈에 강건한 학습",
            "status": "planned",
            "effort": "중",
        },
    ])


def render_tab_improvement_plan():
    st.header("탭 4 — 모델 고도화 재계획")

    meta = load_run_metadata()
    bootstrap = load_bootstrap_ci()
    oof = load_best_oof()
    importance = load_feature_importance()
    results = load_experiment_results()
    stats = load_statistical_comparisons()

    if not meta:
        st.warning("실험 메타데이터가 없습니다. `python scripts/run_experiments.py`를 먼저 실행하세요.")
        return

    best_id = meta.get("best_experiment_id", "—")
    bm = meta.get("best_metrics", {})
    err = _error_breakdown(oof) if not oof.empty else {}

    st.subheader("현재 Best Model 요약")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Best Experiment", best_id)
    c2.metric("Macro-F1 (CV mean)", f"{bm.get('f1_macro_mean', 0):.4f}")
    c3.metric("Recall (worn)", f"{bm.get('recall_worn_mean', 0):.4f}")
    if bootstrap:
        c4.metric("Bootstrap F1 CI", f"[{bootstrap.get('f1_macro_ci_lower', 0):.3f}, {bootstrap.get('f1_macro_ci_upper', 0):.3f}]")
    if err:
        c5.metric("OOF Accuracy", f"{err.get('accuracy', 0):.4f}")

    st.markdown("""
현재 row-level OOF 기준 성능은 **~97%**로 높게 나타나지만,
18개 실험 내 반복 row 구조·confounding(feedrate/clamp) 때문에 **실험 단위 일반화 성능은 별도 검증**이 필요합니다.
아래 재계획은 실험·오분류·피처 분석 인사이트를 바탕으로 **3-Track + 라벨 검증** 전략을 제시합니다.
    """)

    if err:
        st.subheader("오분류 진단 — 고도화 방향 결정 근거")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("총 오분류", err["total_errors"])
        m2.metric("FN (worn 미검출)", err["fn"])
        m3.metric("FP (과잉 경보)", err["fp"])
        m4.metric("Near-threshold", err["near_threshold"])
        m5.metric("High-margin", err["high_margin"])

        fig = go.Figure(data=[
            go.Bar(
                x=["Near-threshold\n(|p-0.5|<0.1)", "High-margin\n(|p-0.5|≥0.2)"],
                y=[err["near_threshold"], err["high_margin"]],
                marker_color=["#FFA726", "#EF5350"],
                text=[err["near_threshold"], err["high_margin"]],
                textposition="auto",
            )
        ])
        fig.update_layout(
            title="오분류 유형 — Threshold tuning vs 구조적 개선 필요성",
            yaxis_title="건수",
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

        if err["near_threshold"] < err["high_margin"]:
            st.info(
                f"Near-threshold 오분류 **{err['near_threshold']}건** vs High-margin **{err['high_margin']}건** → "
                "임계값 조정보다 **공정 분리·experiment-level feature·confounder 통제**가 우선입니다."
            )

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Track A — 평가 체계 강화")
        st.markdown("""
| Action | 목적 |
|--------|------|
| **Experiment-level CV** (18 samples) | row-level F1 과대평가 여부 검증 |
| **feedrate stratified Group CV** | confounder 통제 후 성능 재평가 |
| **Permutation test** | label shuffle null distribution |

**왜 필요한가?**  
동일 experiment의 수천 row가 CV fold에 함께 묶이지만, row-level metric은 여전히 높게 나올 수 있습니다.
실험 단위 metric이 진짜 배포 성능에 더 가깝습니다.
        """)

        if not stats.empty:
            sig_n = int(stats["significant_005"].sum()) if "significant_005" in stats.columns else 0
            st.caption(f"Wilcoxon pairwise: {len(stats)}쌍 중 유의미 {sig_n}쌍 → 모델·샘플링 간 차이 미미, **평가 방식 개선**이 더 urgent")

    with col_right:
        st.subheader("Track B — 오분류 유형별 Targeted Fix")
        st.markdown("""
| 오분류 패턴 | 원인 가설 | Action |
|-------------|-----------|--------|
| **High-margin FP** | Prep/Repositioning/End 구간 | 공정 hard filter + 공정별 threshold |
| **High-margin FN** | worn 신호 미세, feedrate 혼재 | experiment-level aggregated features |
| **Near-threshold** | 임계값 근처 | priority **낮음** (건수 적음) |
        """)
        if err:
            st.caption(
                f"현재 FP {err['fp']}건 / FN {err['fn']}건 — "
                "FP가 더 많으면 idle 구간 필터, FN이 더 많으면 recall-oriented threshold·집계 피처 우선"
            )

    st.subheader("Track C — 피처·모델 Architecture")
    track_c = pd.DataFrame([
        {"Phase": "C1", "내용": "Tracking error (Actual−Command) 강화", "근거": "Z/S spindle follow accuracy"},
        {"Phase": "C2", "내용": "공정별 sub-model (Layer 1/2/3)", "근거": "Machining_Process별 분포 차이"},
        {"Phase": "C3", "내용": "Experiment-level stacking", "근거": "row-level + exp-level ensemble"},
        {"Phase": "C4", "내용": "Confounder residual features", "근거": "feedrate/clamp_pressure 잔차화"},
        {"Phase": "C5", "내용": "1D-CNN / LSTM baseline", "근거": "tabular row-level 한계 보완"},
    ])
    st.dataframe(track_c, use_container_width=True, hide_index=True)

    if not importance.empty:
        top_feats = importance.head(8)
        fig_imp = px.bar(
            top_feats, x="importance", y="feature", orientation="h",
            title="Best Model Top Features → C1/C2 설계 근거",
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"}, height=320)
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption(
            "Z축·Spindle 위치/전압(`Z1_*`, `S1_*`)이 dominant → "
            "공구 마모 직접 신호보다 **공정 단계·위치 정보**가 강함 → 공정별 모델링(C2) 필요"
        )

    st.subheader("Track D — 라벨 품질 검증")
    st.markdown("""
- Experiment majority vote ≠ true label인 실험 → **visual inspection 교차** (탭3 참조)
- `passed_visual_inspection=no` + `tool_condition=unworn` 케이스 sensitivity analysis
- 라벨 노이즈 robust loss (label smoothing) 실험
    """)

    st.subheader("권장 실행 로드맵")
    roadmap = _build_roadmap_table()
    st.dataframe(roadmap, use_container_width=True, hide_index=True)

    fig_road = px.bar(
        roadmap.sort_values("priority"),
        x="priority",
        y="action",
        color="track",
        orientation="h",
        title="우선순위별 고도화 로드맵 (1=즉시, 9=후순위)",
        hover_data=["goal", "effort", "status"],
    )
    fig_road.update_layout(height=420, yaxis={"categoryorder": "total ascending"}, xaxis_title="Priority")
    st.plotly_chart(fig_road, use_container_width=True)

    with st.expander("v1 → v4 진화 경로"):
        st.markdown("""
| 버전 | 내용 | 상태 |
|------|------|------|
| **v1** | Tabular GBDT + Group CV + 통계검정 | ✅ 완료 |
| **v2** | 공정별 sub-model + stacking ensemble | 🔜 다음 |
| **v3** | 1D-CNN on raw time series | 계획 |
| **v4** | 실시간 inference pipeline mockup | 계획 |
        """)

    if not results.empty:
        st.subheader("실험 대비 — 고도화 후 재측정 KPI")
        kpi = pd.DataFrame([
            {"metric": "Macro-F1 (row OOF)", "current": bm.get("f1_macro_mean"), "target_v2": "유지 ≥0.97"},
            {"metric": "Macro-F1 (experiment-level)", "current": "—", "target_v2": "측정 후 ≥0.85 목표"},
            {"metric": "Recall (worn)", "current": bm.get("recall_worn_mean"), "target_v2": "≥0.95 유지"},
            {"metric": "High-margin error rate", "current": f"{err.get('high_margin', 0) / max(err.get('oof_rows', 1), 1):.4f}" if err else "—", "target_v2": "20% 감소"},
            {"metric": "Experiment misclass count", "current": "탭3 참조", "target_v2": "0~1개"},
        ])
        st.dataframe(kpi, use_container_width=True, hide_index=True)
