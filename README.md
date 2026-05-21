# CNC Tool Wear — ML Dashboard

University of Michigan SMART Lab CNC milling dataset 기반 **공구 마모(worn/unworn) 분류** 실험 결과 대시보드입니다.

## Streamlit Cloud 배포

1. GitHub 저장소 연결
2. **Main file path:** `streamlit_app.py`
3. **Python version:** 3.11 (권장)
4. Deploy

## 로컬 실행

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## ML 실험 재실행 (선택)

```bash
pip install -r requirements-dev.txt
python scripts/run_experiments.py
```

## 프로젝트 구조

```
streamlit_app.py          # Streamlit Cloud 진입점
dashboard/
  app.py                  # 대시보드 main()
  tabs/                   # 탭별 UI
  utils/data_loader.py    # results/data 로더
data/                     # 원본 실험 CSV
results/                  # 실험 산출물 (OOF, metrics, importance)
scripts/run_experiments.py
src/                      # 학습·전처리 파이프라인
```
