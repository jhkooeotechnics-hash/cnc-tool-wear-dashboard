"""CNC Tool Wear — Streamlit Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.tabs.tab_experiments import render_tab_experiments
from dashboard.tabs.tab_features import render_tab_features
from dashboard.tabs.tab_improvement_plan import render_tab_improvement_plan
from dashboard.tabs.tab_misclassification import render_tab_misclassification


def main() -> None:
    st.set_page_config(
        page_title="CNC Tool Wear — ML Dashboard",
        page_icon="🔧",
        layout="wide",
    )

    st.title("🔧 CNC Mill Tool Wear — ML 실험 대시보드")
    st.caption("University of Michigan SMART Lab | StratifiedGroupKFold 5-fold OOF")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 실험 결과",
        "🔍 입력 변수 분석",
        "❌ 오분류 심화 분석",
        "🚀 모델 고도화 계획",
    ])

    with tab1:
        render_tab_experiments()

    with tab2:
        render_tab_features()

    with tab3:
        render_tab_misclassification()

    with tab4:
        render_tab_improvement_plan()

    with st.sidebar:
        st.header("About")
        st.markdown("""
**Task:** worn vs unworn 공구 분류  
**CV:** StratifiedGroupKFold (groups=experiment_id)  
**Metrics:** Macro-F1, PR-AUC, Recall(worn), MCC

실험 재실행:
```bash
pip install -r requirements-dev.txt
python scripts/run_experiments.py
streamlit run streamlit_app.py
```
        """)


if __name__ == "__main__":
    main()
