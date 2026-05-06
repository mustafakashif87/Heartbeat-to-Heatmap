# DS3002 Assignment 4 — Heartbeat to Heatmap

Unsupervised Learning, Ensemble Methods & Neural Networks  
**Course:** DS-3002 Data Mining | FAST-NUCES | BSDS | Spring 2026  
**Dataset:** [UCI Cleveland Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)

---

## Dataset Download

1. Go to https://archive.ics.uci.edu/dataset/45/heart+disease
2. Download `processed.cleveland.data`
3. Place it in the `/notebooks` folder

Or use the UCI ML repo via Python:
```python
from ucimlrepo import fetch_ucirepo
heart = fetch_ucirepo(id=45)
```

---

## How to Run the Notebook

```bash
# 1. Install dependencies
pip install -r app/requirements.txt

# 2. Open the notebook
cd notebooks
jupyter notebook Assignment4.ipynb
```

Run all cells top to bottom. The notebook will train models and save
`model.pkl`, `scaler.pkl`, and `feature_cols.json` into the `/app` folder.

---

## How to Run the Streamlit App

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.  
Enter patient values and click **Predict** to get a risk score with SHAP explanation.

---

## Repo Structure

```
DS3002-Assignment4/
├── notebooks/
│   └── Assignment4.ipynb     # Full analysis notebook
├── app/
│   ├── app.py                # Streamlit dashboard
│   ├── model.pkl             # Trained XGBoost model
│   ├── scaler.pkl            # Fitted StandardScaler
│   ├── feature_cols.json     # Feature column order
│   └── requirements.txt      # Python dependencies
└── report/
    └── DS3002_Assignment4_Report.docx
```
