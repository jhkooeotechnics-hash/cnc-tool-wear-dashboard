"""Tab 1: Experiment results with statistical validation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils.data_loader import (
    load_bootstrap_ci,
    load_experiment_results,
    load_mcnemar_tests,
    load_run_metadata,
    load_statistical_comparisons,
)


INTERPRETATIONS = {
    "process_filter": {
        "active_only": "가공 Layer 구간만 사용하면 idle/이동 노이즈가 줄어 성능이 개선되는 경향",
        "exclude_prep": "Prep/Repositioning 제거 시 신호 대 잡음비가 높아짐",
        "all": "전체 공정 포함 시 데이터는 많지만 비가공 구간이 혼입",
    },
    "invalid_filter": {
        "moderate": "README 기준 invalid 센서 구간(feed=50, X=198) 제거가 효과적",
        "none": "필터 없이 raw 사용",
        "strict": "프로그램 번호 조건까지 포함한 강한 필터",
    },
    "sampling": {
        "smote": "합성 oversampling으로 worn 클래스 recall 개선 시도",
        "balanced": "class_weight로 불균형 보정 — tree 모델에서 안정적",
        "borderline": "결정 경계 근처 샘플 oversampling",
        "undersample": "다수 클래스 축소 — variance 증가 가능",
        "smote_tomek": "SMOTE + Tomek links로 노이즈 샘플 정리",
        "none": "샘플링 없음",
    },
}


def _methodology_summary(results: pd.DataFrame) -> str:
    if results.empty:
        return "실험 결과가 없습니다. `python scripts/run_experiments.py`를 실행하세요."

    best = results.sort_values("f1_macro_mean", ascending=False).iloc[0]
    lines = [
        "### 방법론 효과 요약",
        "",
        f"**최고 성능 실험:** `{best['experiment_id']}` ({best['model_name']})",
        f"- Macro-F1: **{best['f1_macro_mean']:.4f}** ± {best.get('f1_macro_std', 0):.4f}",
        f"- Worn Recall: **{best['recall_worn_mean']:.4f}**",
        f"- PR-AUC: **{best['pr_auc_mean']:.4f}**",
        "",
        "#### 전처리",
        f"- 공정 필터 `{best['process_filter']}`: "
        + INTERPRETATIONS["process_filter"].get(best["process_filter"], ""),
        f"- Invalid 필터 `{best['invalid_filter']}`: "
        + INTERPRETATIONS["invalid_filter"].get(best["invalid_filter"], ""),
        f"- 이상치 `{best['outlier_method']}`, 스케일 `{best['scaling']}`, 피처 `{best['feature_set']}`",
        "",
        "#### 샘플링",
        f"- `{best['sampling']}`: "
        + INTERPRETATIONS["sampling"].get(best["sampling"], ""),
        "",
        "#### 모델 비교",
    ]

    by_model = results.groupby("model_name")["f1_macro_mean"].max().sort_values(ascending=False)
    for model, score in by_model.items():
        lines.append(f"- **{model}**: best F1={score:.4f}")

    prep_effect = results.groupby("process_filter")["f1_macro_mean"].mean()
    if len(prep_effect) > 1:
        best_prep = prep_effect.idxmax()
        lines.append(f"\n공정 필터 평균 성능 최고: `{best_prep}` ({prep_effect[best_prep]:.4f})")

    return "\n".join(lines)


def _future_recommendations(results: pd.DataFrame, stats: pd.DataFrame) -> str:
    lines = [
        "### 향후 시도 방안",
        "",
        "1. **공정별 sub-model** — Layer 1/2/3별 모델 분리 (공정 전환 구간 오분류 감소)",
        "2. **Experiment-level stacking** — 18개 실험 단위 집계 피처 + row-level 모델 앙상블",
        "3. **Threshold optimization** — worn recall 우선 목적함수로 0.5 고정 임계값 대체",
        "4. **Group-aware SMOTE** — 실험 단위 oversampling으로 pseudo-independence 문제 완화",
        "5. **1D-CNN / LSTM** — 시계열 원본 활용 (현재 tabular row-level 한계 보완)",
        "6. **Confounder control** — feedrate/clamp_pressure stratified CV로 혼재 변수 통제",
    ]
    if not stats.empty:
        sig = stats[stats["significant_005"]]
        if not sig.empty:
            top = sig.iloc[0]
            lines.append(
                f"\n> 통계검정: `{top['model_a']}` vs `{top['model_b']}` "
                f"유의미 (p={top['p_value']:.4f}, ΔF1={top['delta']:.4f})"
            )
    return "\n".join(lines)


def render_tab_experiments():
    st.header("탭 1 — 실험 결과")
    results = load_experiment_results()
    stats = load_statistical_comparisons()
    mcnemar = load_mcnemar_tests()
    bootstrap = load_bootstrap_ci()
    meta = load_run_metadata()

    if results.empty:
        st.warning("실험 결과 파일이 없습니다. 먼저 `python scripts/run_experiments.py`를 실행하세요.")
        return

    best_id = meta.get("best_experiment_id", results.sort_values("f1_macro_mean", ascending=False).iloc[0]["experiment_id"])
    st.success(f"Best experiment: **{best_id}**")

    if bootstrap:
        st.info(
            f"Bootstrap 95% CI (Macro-F1): "
            f"[{bootstrap.get('f1_macro_ci_lower', 0):.4f}, {bootstrap.get('f1_macro_ci_upper', 0):.4f}] "
            f"(mean={bootstrap.get('f1_macro_bootstrap_mean', 0):.4f})"
        )

    display_cols = [
        "experiment_id", "model_name", "process_filter", "invalid_filter",
        "outlier_method", "sampling", "f1_macro_mean", "f1_macro_std",
        "recall_worn_mean", "pr_auc_mean", "mcc_mean", "roc_auc_mean",
    ]
    display_cols = [c for c in display_cols if c in results.columns]
    show = results[display_cols].sort_values("f1_macro_mean", ascending=False).copy()
    show["is_best"] = show["experiment_id"] == best_id
    st.subheader("전체 실험 테이블")
    st.dataframe(show, use_container_width=True, height=400)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            results.sort_values("f1_macro_mean"),
            x="f1_macro_mean", y="experiment_id", orientation="h",
            error_x="f1_macro_std" if "f1_macro_std" in results.columns else None,
            color="model_name",
            title="Macro-F1 by Experiment (5-fold CV mean ± std)",
        )
        fig.update_layout(height=max(400, len(results) * 22))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        metrics_long = results.melt(
            id_vars=["experiment_id"],
            value_vars=[c for c in ["f1_macro_mean", "recall_worn_mean", "pr_auc_mean", "mcc_mean"] if c in results.columns],
            var_name="metric", value_name="score",
        )
        fig2 = px.bar(metrics_long, x="experiment_id", y="score", color="metric", barmode="group",
                      title="Multi-metric Comparison (Top experiments)")
        fig2.update_xaxes(tickangle=45)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("통계 검증")
    tab_w, tab_m = st.tabs(["Wilcoxon (fold-level)", "McNemar (OOF)"])
    with tab_w:
        if stats.empty:
            st.write("Wilcoxon 비교 결과 없음")
        else:
            st.dataframe(stats.sort_values("p_value"), use_container_width=True)
            sig = stats[stats["significant_005"]]
            st.write(f"유의미한 쌍 (α=0.05): **{len(sig)}** / {len(stats)}")
    with tab_m:
        if mcnemar.empty:
            st.write("McNemar 결과 없음")
        else:
            st.dataframe(mcnemar, use_container_width=True)

    st.markdown(_methodology_summary(results))
    st.markdown(_future_recommendations(results, stats))

    with st.expander("Stage별 실험 설계"):
        st.markdown("""
| Stage | 내용 |
|-------|------|
| S1 | Baseline 4 models × 2 preprocessing |
| S2 | LightGBM × 6 sampling strategies |
| S3 | Top preprocessing × 4 model families |
| S4 | LightGBM fine-tuned hyperparameters + SMOTE |

**CV:** StratifiedGroupKFold (5-fold, groups=experiment_id)  
**OOF:** 각 row에 대해 out-of-fold 예측 저장
        """)
