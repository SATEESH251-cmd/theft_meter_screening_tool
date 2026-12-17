from pathlib import Path
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "data" / "sample_consumption.csv"
MODEL_PATH = BASE_DIR / "models" / "isolation_forest.joblib"

st.set_page_config(page_title="Theft & Meter-Fault Screening", page_icon="⚡", layout="wide")

REQUIRED = ["consumer_id", "month", "units_consumed", "meter_reading", "billed_amount", "tariff_per_unit"]
FEATURES = ["avg_units", "std_units", "last_units", "drop_pct", "zero_month_ratio",
            "flatline_ratio", "bill_gap_pct", "reading_change_cv", "month_count"]

def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df["consumer_id"] = df["consumer_id"].astype(str).str.strip()
    df["month"] = df["month"].astype(str).str.strip()
    for col in ["units_consumed", "meter_reading", "billed_amount", "tariff_per_unit"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED)
    df = df[(df["units_consumed"] >= 0) & (df["meter_reading"] >= 0) &
            (df["billed_amount"] >= 0) & (df["tariff_per_unit"] >= 0)]
    df = df.drop_duplicates(subset=["consumer_id", "month"], keep="last")
    return df.sort_values(["consumer_id", "month"])

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for cid, g in df.groupby("consumer_id"):
        g = g.sort_values("month")
        units = g["units_consumed"].astype(float)
        readings = g["meter_reading"].astype(float)
        bills_expected = g["units_consumed"] * g["tariff_per_unit"]
        bill_gap = (g["billed_amount"] - bills_expected).abs() / bills_expected.replace(0, np.nan)
        reading_changes = readings.diff().dropna().clip(lower=0)
        avg = float(units.mean())
        recent = float(units.tail(min(3, len(units))).mean())
        prior = float(units.iloc[:-3].mean()) if len(units) > 3 else avg
        drop_pct = max(0.0, (prior - recent) / max(prior, 1.0) * 100)
        records.append({
            "consumer_id": cid,
            "avg_units": avg,
            "std_units": float(units.std(ddof=0)),
            "last_units": float(units.iloc[-1]),
            "drop_pct": drop_pct,
            "zero_month_ratio": float((units <= 1).mean()),
            "flatline_ratio": float((readings.diff().fillna(0).abs() <= 0.01).mean()),
            "bill_gap_pct": float(bill_gap.replace([np.inf, -np.inf], np.nan).fillna(0).mean() * 100),
            "reading_change_cv": float(reading_changes.std(ddof=0) / max(reading_changes.mean(), 1.0)),
            "month_count": int(len(g)),
        })
    return pd.DataFrame(records).replace([np.inf, -np.inf], np.nan).fillna(0)

def train_model(features: pd.DataFrame):
    model = Pipeline([
        ("scale", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=250, contamination=0.08, random_state=42))
    ])
    model.fit(features[FEATURES])
    return model

def score_consumers(features: pd.DataFrame, model):
    out = features.copy()
    # Higher raw anomaly score = more unusual; convert to percentile for readability.
    raw = -model.decision_function(out[FEATURES])
    out["anomaly_score"] = (pd.Series(raw).rank(pct=True) * 100).round(1).values
    out["rule_drop"] = out["drop_pct"] >= 45
    out["rule_zero"] = out["zero_month_ratio"] >= 0.25
    out["rule_flatline"] = out["flatline_ratio"] >= 0.20
    out["rule_bill_gap"] = out["bill_gap_pct"] >= 15
    rule_count = out[["rule_drop", "rule_zero", "rule_flatline", "rule_bill_gap"]].sum(axis=1)
    # Weighted screening score combines anomaly ranking and transparent rule evidence.
    out["risk_score"] = (0.65 * out["anomaly_score"] + 8.75 * rule_count).clip(0, 100).round(1)
    out["risk_level"] = pd.cut(out["risk_score"], [-1, 39, 69, 100],
                               labels=["Low", "Medium", "High"]).astype(str)
    reasons = []
    for _, r in out.iterrows():
        why = []
        if r["rule_drop"]: why.append(f"recent consumption drop {r['drop_pct']:.0f}%")
        if r["rule_zero"]: why.append(f"near-zero months {r['zero_month_ratio']*100:.0f}%")
        if r["rule_flatline"]: why.append(f"flat meter readings {r['flatline_ratio']*100:.0f}%")
        if r["rule_bill_gap"]: why.append(f"billing mismatch {r['bill_gap_pct']:.0f}%")
        if r["anomaly_score"] >= 80: why.append("unusual combined consumption pattern")
        reasons.append("; ".join(why) if why else "model-ranked pattern; review history")
    out["inspection_reason"] = reasons
    return out.sort_values(["risk_score", "anomaly_score"], ascending=False).reset_index(drop=True)

def load_uploaded(upload):
    if upload is None:
        return pd.read_csv(DEFAULT_DATA)
    return pd.read_csv(upload)

st.title("⚡ Theft & Meter-Fault Screening Tool")
st.caption("Decision-support screening: ranks unusual meter/consumption patterns for human inspection. A high score is not proof of theft.")
with st.sidebar:
    st.header("Data & screening")
    uploaded = st.file_uploader("Upload monthly consumer CSV", type=["csv"])
    contamination = st.slider("Expected anomaly fraction (model training)", 0.01, 0.25, 0.08, 0.01)
    st.info("Required fields: consumer_id, month, units_consumed, meter_reading, billed_amount, tariff_per_unit.")
    st.caption("The sample dataset is synthetic and intended for demonstration.")

try:
    raw = load_uploaded(uploaded)
    cleaned = clean_data(raw)
    if cleaned.empty:
        st.error("No valid rows remain after cleaning. Check the uploaded file.")
        st.stop()
    features = build_features(cleaned)
    # Train on the current data so uploaded datasets are supported without a stale model.
    model = Pipeline([
        ("scale", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=250, contamination=contamination, random_state=42))
    ])
    model.fit(features[FEATURES])
    scores = score_consumers(features, model)
except Exception as e:
    st.error(f"Could not process dataset: {e}")
    st.stop()

high = int((scores["risk_level"] == "High").sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Consumers screened", f"{len(scores):,}")
c2.metric("High-priority cases", f"{high:,}")
c3.metric("Monthly records", f"{len(cleaned):,}")
c4.metric("Rows removed", f"{len(raw)-len(cleaned):,}")

st.subheader("Top 10 consumers for first inspection")
top10 = scores.head(10).copy()
display_cols = ["consumer_id", "risk_score", "risk_level", "anomaly_score", "drop_pct",
                "zero_month_ratio", "flatline_ratio", "bill_gap_pct", "inspection_reason"]
st.dataframe(top10[display_cols].rename(columns={
    "consumer_id":"Consumer ID", "risk_score":"Risk score", "risk_level":"Priority",
    "anomaly_score":"Anomaly percentile", "drop_pct":"Consumption drop %",
    "zero_month_ratio":"Near-zero month ratio", "flatline_ratio":"Flatline ratio",
    "bill_gap_pct":"Billing gap %", "inspection_reason":"Reason for inspection"
}), use_container_width=True, hide_index=True)

csv_bytes = top10[display_cols].to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download Top 10 inspection list", csv_bytes,
                   "top_10_inspection_list.csv", "text/csv")

left, right = st.columns(2)
with left:
    st.subheader("Risk distribution")
    risk_counts = scores["risk_level"].value_counts().reindex(["High","Medium","Low"], fill_value=0).reset_index()
    risk_counts.columns = ["Risk level", "Consumers"]
    st.plotly_chart(px.bar(risk_counts, x="Risk level", y="Consumers", color="Risk level"),
                    use_container_width=True)
with right:
    st.subheader("Risk score distribution")
    st.plotly_chart(px.histogram(scores, x="risk_score", nbins=20, title="Consumers by risk score"),
                    use_container_width=True)

st.subheader("Explore a consumer")
selected = st.selectbox("Consumer ID", scores["consumer_id"].tolist())
detail = cleaned[cleaned["consumer_id"] == selected].sort_values("month")
detail_score = scores[scores["consumer_id"] == selected].iloc[0]
a, b, c = st.columns(3)
a.metric("Risk score", f"{detail_score['risk_score']}/100")
b.metric("Priority", detail_score["risk_level"])
c.metric("Consumption drop", f"{detail_score['drop_pct']:.1f}%")
st.plotly_chart(px.line(detail, x="month", y="units_consumed", markers=True,
                        title=f"Monthly consumption — {selected}"),
                use_container_width=True)
st.dataframe(detail, use_container_width=True, hide_index=True)

with st.expander("How the score works"):
    st.markdown("""
    - **Isolation Forest:** unsupervised model that identifies consumers whose combined features differ from the dataset.
    - **Rules:** recent consumption drop ≥45%, near-zero consumption in ≥25% of months, flat meter readings in ≥20% of months, or average billing mismatch ≥15%.
    - **Risk score:** 65% anomaly percentile + 8.75 points per triggered rule, capped at 100.
    - **Important:** thresholds are illustrative. Validate them with utility experts, meter types, seasonality, tariff rules and confirmed inspection outcomes before operational use.
    """)
with st.expander("Data quality summary"):
    st.write("Rows before cleaning:", len(raw))
    st.write("Rows after cleaning:", len(cleaned))
    st.write("Consumers with fewer than 6 months:", int((features["month_count"] < 6).sum()))
    st.write("Missing values after cleaning:", int(cleaned.isna().sum().sum()))
