from pathlib import Path
import joblib
import pandas as pd
from app import clean_data, build_features, FEATURES, DEFAULT_DATA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

base = Path(__file__).resolve().parent
df = clean_data(pd.read_csv(DEFAULT_DATA))
features = build_features(df)
model = Pipeline([
    ("scale", StandardScaler()),
    ("iforest", IsolationForest(n_estimators=250, contamination=0.08, random_state=42))
])
model.fit(features[FEATURES])
(base / "models").mkdir(exist_ok=True)
joblib.dump({"model": model, "features": FEATURES}, base / "models" / "isolation_forest.joblib")
print(f"Saved model trained on {len(features)} consumers.")
