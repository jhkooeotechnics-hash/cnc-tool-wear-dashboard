"""Tab 2: Input variable / feature analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from dashboard.utils.data_loader import load_feature_importance, load_raw_merged
from src.data.loader import SENSOR_COLS
from src.evaluation.statistical_tests import compare_feature_groups


def _advanced_hints(corr: pd.DataFrame, feat_stats: pd.DataFrame, top_feats: list[str]) -> str:
    lines = ["### EDA 추가 인사이트", ""]
    if not feat_stats.empty:
        sig_imp = feat_stats[(feat_stats["group"] == "important") & feat_stats["significant_005"]]
        sig_unimp = feat_stats[(feat_stats["group"] == "unimportant") & feat_stats["significant_005"]]
        lines.append(f"- 중요 변수 중 worn/unworn **유의미 차이**: {len(sig_imp)}개")
        lines.append(f"- 비중요 변수 중 유의미 차이(잠재적 미활용 신호): {len(sig_unimp)}개")
        if not sig_imp.empty:
            top = sig_imp.nlargest(3, "mean_diff", keep="all")
            for _, r in top.iterrows():
                lines.append(f"  - `{r['feature']}`: worn-unworn diff={r['mean_diff']:.4f} (p={r['p_value']:.2e})")

    if len(top_feats) >= 2 and not corr.empty:
        sub = corr.loc[top_feats[:8], top_feats[:8]]
        pairs = []
        for i, a in enumerate(sub.columns):
            for b in sub.columns[i + 1:]:
                pairs.append((a, b, abs(sub.loc[a, b])))
        pairs.sort(key=lambda x: x[2], reverse=True)
        if pairs:
            a, b, v = pairs[0]
            lines.append(f"- Top feature 간 최고 상관: `{a}` ↔ `{b}` (|r|={v:.3f})")

    lines.extend([
        "",
        "### 해석 힌트",
        "- **Tracking error** (`err_*`) 변수는 명령-실측 괴리 → 공구 마모 시 follow accuracy 저하 신호",
        "- **Spindle(S1) 전류/전력** 계열은 cutting load proxy",
        "- **feedrate/clamp_pressure**는 confounder — 공구 상태와 실험 설계가 entangled",
        "- **Machining_Process**별 분포 차이 → 공정별 정규화 또는 sub-model 고려",
    ])
    return "\n".join(lines)


def render_tab_features():
    st.header("탭 2 — 입력 변수 분석")
    importance = load_feature_importance()
    raw = load_raw_merged()

    if importance.empty or raw.empty:
        st.warning("Feature importance 또는 원본 데이터가 없습니다.")
        return

    top_k = st.slider("Top-K important features", 5, 25, 12)
    imp_top = importance.head(top_k)["feature"].tolist()
    imp_bottom = importance.tail(top_k)["feature"].tolist()

    sensor_df = raw[SENSOR_COLS].copy()
    for col in ["feedrate", "clamp_pressure"]:
        if col in importance["feature"].values:
            sensor_df[col] = raw[col]

    available_top = [f for f in imp_top if f in sensor_df.columns or f.startswith("err_") or f.startswith("proc_")]
    available_bot = [f for f in imp_bottom if f in sensor_df.columns]

    if not available_top:
        available_top = [f for f in imp_top if f in raw.columns]

    st.subheader("Feature Importance (Best Model)")
    fig_imp = px.bar(importance.head(20), x="importance", y="feature", orientation="h",
                     title="Top 20 Features")
    fig_imp.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
    st.plotly_chart(fig_imp, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Important features**")
        st.write(imp_top)
    with col2:
        st.markdown("**Low-importance features**")
        st.write(imp_bottom)

    analysis_df = raw.copy()
    for axis in ["X1", "Y1", "Z1", "S1"]:
        for suffix in ["ActualVelocity", "CommandVelocity"]:
            a, c = f"{axis}_{suffix}", f"{axis}_CommandVelocity" if suffix == "ActualVelocity" else None
            if suffix == "ActualVelocity" and f"{axis}_ActualVelocity" in raw.columns and f"{axis}_CommandVelocity" in raw.columns:
                analysis_df[f"err_{axis}_ActualVelocity"] = raw[f"{axis}_ActualVelocity"] - raw[f"{axis}_CommandVelocity"]

    numeric_feats = [f for f in imp_top + imp_bottom if f in analysis_df.columns]
    if numeric_feats:
        feat_stats = compare_feature_groups(
            analysis_df, imp_top[: min(10, len(imp_top))], imp_bottom[: min(10, len(imp_bottom))]
        )
        st.subheader("Important vs Unimportant — Worn/Unworn 통계 비교 (Mann-Whitney U)")
        if not feat_stats.empty:
            st.dataframe(feat_stats.sort_values("p_value"), use_container_width=True)

            fig_box = go.Figure()
            for feat in numeric_feats[:6]:
                for label, val in [("unworn", 0), ("worn", 1)]:
                    mask = raw["tool_condition"] == ("worn" if val else "unworn")
                    fig_box.add_trace(go.Box(
                        y=analysis_df.loc[mask, feat],
                        name=f"{feat[:20]} ({'worn' if val else 'unworn'})",
                        visible=feat == numeric_feats[0],
                    ))
            st.plotly_chart(fig_box, use_container_width=True)

            selected = st.selectbox("Boxplot feature", numeric_feats)
            fig_sel = px.box(
                analysis_df, x="tool_condition", y=selected, color="Machining_Process",
                title=f"{selected} by tool condition & process",
            )
            st.plotly_chart(fig_sel, use_container_width=True)
        else:
            feat_stats = pd.DataFrame()
    else:
        feat_stats = pd.DataFrame()

    st.subheader("상관관계 분석")
    corr_cols = [c for c in numeric_feats if c in analysis_df.select_dtypes(include=[np.number]).columns][:15]
    if len(corr_cols) >= 2:
        corr = analysis_df[corr_cols].corr()
        fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto", title="Feature Correlation (Top features)")
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        corr = pd.DataFrame()

    st.subheader("공정(Machining_Process)별 패턴")
    proc_feat = st.selectbox("공정별 분석 변수", [c for c in SENSOR_COLS if c in raw.columns][:20], index=6)
    fig_proc = px.box(raw, x="Machining_Process", y=proc_feat, color="tool_condition",
                      title=f"{proc_feat} by Process & Tool Condition")
    fig_proc.update_xaxes(tickangle=45)
    st.plotly_chart(fig_proc, use_container_width=True)

    st.subheader("Confounder 탐색: feedrate × clamp_pressure")
    cross = raw.groupby(["feedrate", "clamp_pressure", "tool_condition"]).size().reset_index(name="count")
    st.dataframe(cross, use_container_width=True)
    fig_cross = px.bar(cross, x="feedrate", y="count", color="tool_condition", facet_col="clamp_pressure",
                       title="Experiment design confounding check")
    st.plotly_chart(fig_cross, use_container_width=True)

    st.markdown(_advanced_hints(corr, feat_stats, imp_top))
