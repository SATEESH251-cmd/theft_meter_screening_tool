# Theft & Meter-Fault Screening Tool

An advanced Python dashboard that ranks electricity consumers for **human-led inspection** using data cleaning, per-meter feature engineering, Isolation Forest anomaly detection, and transparent screening rules.

> **Important:** This is a decision-support prototype. An anomaly or high risk score is not proof of electricity theft or meter tampering. Real deployments require utility-approved data, calibrated thresholds, privacy/security controls, and human verification.

## Features
- CSV upload and data validation / cleaning
- Per-consumer feature engineering
- Isolation Forest unsupervised anomaly model
- Explainable rules for consumption drops, near-zero months, flatline readings, and billing gaps
- Risk score and ranked Top 10 inspection shortlist
- Interactive charts and per-consumer consumption history
- Downloadable Top 10 CSV
- Synthetic sample dataset (300 consumers × 12 months)

## Technology
Python 3.10+, Streamlit, Pandas, NumPy, scikit-learn, Plotly, Joblib.

## Project structure
```text
theft_meter_screening_tool/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── sample_consumption.csv
├── models/
│   └── isolation_forest.joblib
└── train_model.py
```

## Setup (Windows)
1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open Command Prompt in the project folder.
4. Create and activate a virtual environment:
   ```bat
   py -m venv .venv
   .venv\\Scripts\\activate
   ```
5. Install dependencies:
   ```bat
   py -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Run the dashboard:
   ```bat
   streamlit run app.py
   ```
7. Streamlit will open the local dashboard in your browser (usually `http://localhost:8501`).

## Setup (Linux / macOS)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## CSV format
Required columns:
- `consumer_id`: stable consumer identifier
- `month`: month label (e.g. `2026-01`)
- `units_consumed`: billed/recorded energy units for the month (kWh)
- `meter_reading`: cumulative meter register reading
- `billed_amount`: billed amount for the month
- `tariff_per_unit`: applicable per-unit tariff

Optional columns are preserved but not used by the current model. One row per consumer per month is expected. Duplicate consumer-month rows are reduced to the last row during cleaning.

## Model and score
The app trains an Isolation Forest on consumer-level features each time the data is loaded. The training script also creates a reusable serialized model at `models/isolation_forest.joblib`.

Features include average and standard deviation of monthly units, latest units, recent-vs-prior drop percentage, near-zero month ratio, flatline meter-reading ratio, billing gap percentage, reading-change coefficient of variation, and month count.

The risk score combines anomaly percentile (65%) with rule evidence (8.75 points per triggered rule), capped at 100. The model's `contamination` setting is configurable in the sidebar.

## Train / save a model manually
```bash
python train_model.py
```
This writes `models/isolation_forest.joblib`. The dashboard retrains for the currently loaded dataset so it can support uploaded CSVs.

## Limitations / responsible use
- Synthetic sample data is not representative of a real distribution utility.
- Seasonal usage, occupancy, sanctioned load, meter replacement, outages, estimated bills, tariff changes, and customer category can all create legitimate anomalies.
- Do not automatically disconnect, penalize, or accuse a consumer based on this score.
- Validate with confirmed field inspection outcomes and monitor false positives / false negatives.
- Apply access controls, data minimization, retention policies, and applicable local regulations before using real customer data.
