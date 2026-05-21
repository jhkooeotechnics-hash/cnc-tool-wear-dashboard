"""Tab 3: Misclassification deep dive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from dashboard.utils.data_loader import load_best_oof, load_raw_merged, load_run_metadata


def _label_noise_analysis(oof: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Check if misclassified experiments contradict metadata patterns."""
    rows = []
    for exp_id, grp in oof.groupby("experiment_id"):
        true_label = grp["tool_condition"].iloc[0]
        pred_majority = "worn" if grp["prob_worn"].mean() >= 0.5 else "unworn"
        exp_meta = raw[raw["experiment_id"] == exp_id].iloc[0]
        rows.append({
            "experiment_id": exp_id,
            "true_label": true_label,
            "pred_majority": pred_majority,
            "mean_prob_worn": grp["prob_worn"].mean(),
            "error_rate": 1 - grp["correct"].mean(),
            "feedrate": exp_meta["feedrate"],
            "clamp_pressure": exp_meta["clamp_pressure"],
            "machining_finalized": exp_meta["machining_finalized"],
            "passed_visual_inspection": exp_meta["passed_visual_inspection"],
            "possible_label_issue": pred_majority != true_label and grp["margin"].mean() > 0.15,
        })
    return pd.DataFrame(rows)


def _improvement_ideas(oof: pd.DataFrame, exp_analysis: pd.DataFrame) -> str:
    fn = oof[oof["error_type"] == "FN"]
    fp = oof[oof["error_type"] == "FP"]
    near = oof[(oof["correct"] == 0) & (oof["margin"] < 0.1)]
    far = oof[(oof["correct"] == 0) & (oof["margin"] >= 0.2)]

    lines = [
        "### 모델 고도화 아이디어 (오분류 기반)",
        "",
        f"- **False Negative (worn 미검출):** {len(fn):,}건 — 공정 중 cutting load 변화 미포착 가능",
        f"- **False Positive (과잉 경보):** {len(fp):,}건 — idle/전환 구간에서 worn으로 오인",
        f"- **Near-threshold errors (|p-0.5|<0.1):** {len(near):,}건 — threshold tuning으로 개선 여지",
        f"- **High-margin errors (|p-0.5|≥0.2):** {len(far):,}건 — 구조적 한계 또는 라벨/공정 혼재",
        "",
    ]

    if not exp_analysis.empty:
        suspicious = exp_analysis[exp_analysis["possible_label_issue"]]
        if not suspicious.empty:
            lines.append("#### 라벨링 의심 실험")
            for _, r in suspicious.iterrows():
                lines.append(
                    f"- Exp `{int(r['experiment_id'])}`: true={r['true_label']}, "
                    f"pred_majority={r['pred_majority']}, mean_prob={r['mean_prob_worn']:.3f}, "
                    f"visual={r['passed_visual_inspection']}"
                )

    if not fn.empty and "Machining_Process" in fn.columns:
        top_proc_fn = fn["Machining_Process"].value_counts().head(3)
        lines.append("\n#### FN 다발 공정")
        for proc, cnt in top_proc_fn.items():
            lines.append(f"- `{proc}`: {cnt}건")

    lines.extend([
        "",
        "#### 권장 고도화 순서",
        "1. Near-threshold → **PR-curve 기반 threshold** (worn recall ≥ 0.90 목표)",
        "2. FP 다발 공정 → **Prep/Repositioning hard filter** 또는 공정별 threshold",
        "3. High-margin FN → **experiment-level feature** 추가 (시계열 통계)",
        "4. 라벨 의심 실험 → **visual inspection 교차검증** 후 sensitivity analysis",
        "5. feedrate confounding → **stratified Group CV** + feedrate residual features",
    ])
    return "\n".join(lines)


def render_tab_misclassification():
    st.header("탭 3 — 오분류 데이터 심화 분석")
    oof = load_best_oof()
    raw = load_raw_merged()
    meta = load_run_metadata()

    if oof.empty:
        st.warning("OOF 예측 파일이 없습니다.")
        return

    best_id = meta.get("best_experiment_id", "unknown")
    st.info(f"Best model OOF: **{best_id}** | Total OOF rows: {len(oof):,}")

    errors = oof[oof["correct"] == 0].copy()
    st.metric("OOF Accuracy", f"{oof['correct'].mean():.4f}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("FN (miss worn)", len(oof[oof["error_type"] == "FN"]))
    c2.metric("FP (false alarm)", len(oof[oof["error_type"] == "FP"]))
    c3.metric("Near-threshold errors", len(errors[errors["margin"] < 0.1]))
    c4.metric("High-margin errors", len(errors[errors["margin"] >= 0.2]))

    st.subheader("오분류 유형 분포")
    fig_err = px.scatter(
        oof, x="prob_worn", y="margin", color="error_type",
        hover_data=["experiment_id", "Machining_Process", "feedrate"],
        title="Prediction probability vs margin from threshold 0.5",
    )
    fig_err.add_vline(x=0.5, line_dash="dash", line_color="red")
    st.plotly_chart(fig_err, use_container_width=True)

    st.subheader("케이스 샘플링 — 직접 검토")
    error_filter = st.multiselect(
        "Error type", ["FN", "FP", "correct"],
        default=["FN", "FP"],
    )
    margin_filter = st.selectbox(
        "Margin filter",
        ["all", "near_threshold (<0.1)", "high_margin (>=0.2)", "medium (0.1~0.2)"],
    )
    subset = oof[oof["error_type"].isin(error_filter)].copy()
    if margin_filter == "near_threshold (<0.1)":
        subset = subset[subset["margin"] < 0.1]
    elif margin_filter == "high_margin (>=0.2)":
        subset = subset[subset["margin"] >= 0.2]
    elif margin_filter == "medium (0.1~0.2)":
        subset = subset[(subset["margin"] >= 0.1) & (subset["margin"] < 0.2)]

    n_sample = st.slider("Sample size", 1, min(50, max(1, len(subset))), min(10, len(subset)))
    if len(subset) == 0:
        st.write("조건에 맞는 샘플 없음")
    else:
        sample = subset.sample(n=min(n_sample, len(subset)), random_state=42)
        st.dataframe(
            sample[[
                "global_row_id", "experiment_id", "row_id", "tool_condition",
                "Machining_Process", "feedrate", "clamp_pressure",
                "prob_worn", "y_pred", "margin", "error_type",
            ]],
            use_container_width=True,
        )

        sel_idx = st.number_input("Inspect global_row_id", min_value=0, max_value=int(raw.index.max()), value=int(sample.iloc[0]["global_row_id"]))
        row_oof = oof[oof["global_row_id"] == sel_idx]
        if not row_oof.empty:
            r = row_oof.iloc[0]
            exp_id = int(r["experiment_id"])
            row_id = int(r["row_id"])
            st.markdown(f"""
**선택 케이스:** Exp `{exp_id}` row `{row_id}`  
- True: **{r['tool_condition']}** | Pred: **{'worn' if r['y_pred']==1 else 'unworn'}** | prob_worn={r['prob_worn']:.4f}  
- Process: `{r['Machining_Process']}` | feedrate={r['feedrate']} | clamp={r['clamp_pressure']}  
- Margin: {r['margin']:.4f} ({'near threshold' if r['margin']<0.1 else 'high confidence error'})
            """)

            exp_ts = raw[raw["experiment_id"] == exp_id].sort_values("row_id")
            sensor_cols = [c for c in exp_ts.columns if c.startswith(("X1_", "Y1_", "S1_")) and "Current" in c][:4]
            fig_ts = go.Figure()
            for sc in sensor_cols:
                fig_ts.add_trace(go.Scatter(
                    x=exp_ts["row_id"], y=exp_ts[sc], mode="lines", name=sc,
                ))
            fig_ts.add_vline(x=row_id, line_dash="dot", line_color="red", annotation_text="selected")
            fig_ts.update_layout(title=f"Experiment {exp_id} sensor traces", height=400)
            st.plotly_chart(fig_ts, use_container_width=True)

    st.subheader("Near-threshold vs High-margin 비교")
    near_err = errors[errors["margin"] < 0.1]
    far_err = errors[errors["margin"] >= 0.2]
    compare_rows = []
    for name, grp in [("near_threshold", near_err), ("high_margin", far_err)]:
        if grp.empty:
            continue
        compare_rows.append({
            "group": name,
            "count": len(grp),
            "FN_ratio": (grp["error_type"] == "FN").mean(),
            "FP_ratio": (grp["error_type"] == "FP").mean(),
            "avg_feedrate": grp["feedrate"].mean(),
            "top_process": grp["Machining_Process"].mode().iloc[0] if len(grp) else "",
        })
    if compare_rows:
        cmp_df = pd.DataFrame(compare_rows)
        st.dataframe(cmp_df, use_container_width=True)
        st.markdown("""
- **Near-threshold:** 임계값 0.5 근처 → threshold 조정·calibration으로 개선 가능성 높음
- **High-margin:** 모델이 확신했지만 틀림 → 공정 혼재, confounding, 또는 라벨 노이즈 의심
        """)

    st.subheader("Experiment-level 오분류 & 라벨링 검토")
    exp_analysis = _label_noise_analysis(oof, raw)
    st.dataframe(exp_analysis, use_container_width=True)

    wrong_exp = exp_analysis[exp_analysis["true_label"] != exp_analysis["pred_majority"]]
    if not wrong_exp.empty:
        st.warning(f"Experiment majority vote 오분류: {len(wrong_exp)}개 실험")
        fig_exp = px.bar(wrong_exp, x="experiment_id", y="mean_prob_worn", color="true_label",
                         title="Misclassified experiments — mean prob_worn")
        st.plotly_chart(fig_exp, use_container_width=True)

    vis_cross = raw.groupby(["tool_condition", "passed_visual_inspection"]).size().reset_index(name="n")
    st.subheader("Visual inspection vs tool_condition 교차")
    st.dataframe(vis_cross, use_container_width=True)

    st.markdown(_improvement_ideas(oof, exp_analysis))
