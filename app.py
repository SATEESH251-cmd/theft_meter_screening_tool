from pathlib import Path
import html
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "data" / "sample_consumption.csv"

INK = "#1A1B22"
RISK = {"High": "#BA1A1A", "Medium": "#D97707", "Low": "#0F766E"}
# level -> (accent, container, on-container)
LEVEL = {"High": ("#BA1A1A", "#FFDAD6", "#93000A"),
         "Medium": ("#B56100", "#FFEDE3", "#6E3900"),
         "Low": ("#0F766E", "#CCFBF1", "#115E59")}

REQUIRED = ["consumer_id", "month", "units_consumed", "meter_reading", "billed_amount", "tariff_per_unit"]
FEATURES = ["avg_units", "std_units", "last_units", "drop_pct", "zero_month_ratio",
            "flatline_ratio", "bill_gap_pct", "reading_change_cv", "month_count"]

st.set_page_config(page_title="GridWatch | Inspection Queue", page_icon="⚡",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Geist:wght@400;500;600&family=Geist+Mono:wght@500&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=block');
:root{--bg:#FBF8FF;--s-low:#F4F2FC;--s-mid:#EEEDF7;--ink:#1A1B22;--mute:#444653;--line:#C4C5D5;--pri:#00288E;--pri-h:#1E40AF;--inv:#101828;color-scheme:light;}
.material-symbols-outlined{font-family:'Material Symbols Outlined';font-weight:400;font-style:normal;font-feature-settings:'liga';display:inline-block;width:1em;height:1em;line-height:1;overflow:hidden;white-space:nowrap;vertical-align:middle;}
.stApp{background:var(--bg);color:var(--ink);}
.stApp,.stApp p,.stApp label,.stApp input,.stApp button,.stApp li{font-family:'Geist',sans-serif;}
.block-container{max-width:1440px;padding:28px 28px 40px;}
header[data-testid="stHeader"]{background:transparent;}
.stAppDeployButton,[data-testid="stDeployButton"],#MainMenu,footer{display:none !important;}

/* keep text readable even if Streamlit runs in its dark theme */
.sb-h,.req-h,.chips span,.who b,.h2,.big,.wh,.wy,.mini b,.dq b{color:var(--ink);}
[data-testid="stFileUploaderDropzoneInstructions"],[data-testid="stFileUploaderDropzoneInstructions"] *,[data-testid="stFileUploaderDropzone"] small{color:var(--mute) !important;}
[data-testid="stFileUploaderDropzone"] button,[data-testid="stFileUploaderDropzone"] button *{color:#fff !important;}
[data-testid="stSlider"] label p{color:var(--ink);}
[data-testid="stSliderThumbValue"]{color:var(--pri);}
[data-testid="stSlider"] [role="slider"]{background:var(--pri);box-shadow:none;}
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"]{color:var(--mute);}
[data-baseweb="select"] *{color:var(--ink);}
[data-testid="stExpander"]{background:#fff;border:1px solid var(--line);border-radius:12px;}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:var(--ink);}
[data-testid="stSidebarCollapseButton"] *,header[data-testid="stHeader"] *{color:var(--mute);}

/* sidebar */
[data-testid="stSidebar"]{background:var(--s-low);border-right:1px solid var(--line);}
[data-testid="stSidebar"][aria-expanded="true"]{min-width:300px;max-width:300px;width:300px;}
[data-testid="stSidebarUserContent"]{padding:24px 20px;}
.sb-h{display:flex;align-items:center;gap:8px;font-family:'Space Grotesk',sans-serif;font-size:20px;line-height:26px;font-weight:600;letter-spacing:-.15px;}
.sb-h .material-symbols-outlined{font-size:20px;color:var(--pri);}
.sb-p{font-size:13px;line-height:18px;color:var(--mute);margin:4px 0 20px;}
[data-testid="stSidebar"] label p{font-size:13px;font-weight:600;color:var(--ink);}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:1px dashed var(--line);border-radius:12px;}
[data-testid="stFileUploaderDropzone"] button{background:var(--pri);color:#fff;border:0;border-radius:8px;font-weight:600;width:100%;}
[data-testid="stFileUploaderDropzone"] button:hover{background:var(--pri-h);color:#fff;}
.st-key-panel_slider{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 16px 4px;margin:16px 0;}
.req{background:var(--s-mid);border:1px solid var(--line);border-radius:12px;padding:16px;}
.req-h{display:flex;align-items:center;gap:4px;font-size:13px;font-weight:600;margin-bottom:8px;}
.req-h .material-symbols-outlined{font-size:16px;color:var(--pri);}
.chips{display:flex;flex-wrap:wrap;gap:4px;}
.chips span{font-family:'Geist Mono',monospace;font-size:12px;font-weight:500;background:#fff;border:1px solid var(--line);border-radius:6px;padding:4px 8px;}
.sb-f{display:flex;align-items:center;gap:8px;border-top:1px solid var(--line);margin-top:20px;padding-top:16px;font-size:13px;color:var(--mute);}
.sb-f i{width:8px;height:8px;border-radius:50%;background:#0F766E;flex:none;}

/* top bar and hero */
.topbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:24px;}
.pill{font-size:11px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;color:var(--pri);background:var(--s-low);border:1px solid var(--line);border-radius:9999px;padding:4px 12px;}
.meta{font-size:13px;color:var(--mute);font-variant-numeric:tabular-nums;}
.hero{background:var(--inv);color:#F1F0FA;border-radius:16px;padding:24px;display:flex;flex-direction:column;gap:16px;margin-bottom:24px;}
.hero .brand{font-size:13px;font-weight:600;color:#B8C4FF;}
.hero-t{font-family:'Space Grotesk',sans-serif;font-size:28px;line-height:34px;font-weight:700;letter-spacing:-.25px;max-width:768px;text-wrap:balance;margin-top:8px;}
.hero p{font-size:14px;line-height:20px;color:#C4C5D5;max-width:768px;margin:8px 0 0;}
.bar{display:flex;gap:2px;height:12px;border-radius:9999px;overflow:hidden;background:#33343C;}
.bar i{display:block;height:100%;}
.keys{display:flex;flex-wrap:wrap;gap:8px 24px;margin-top:8px;font-size:13px;font-variant-numeric:tabular-nums;}
.keys span{display:flex;align-items:center;gap:8px;}
.keys i{width:10px;height:10px;border-radius:50%;}
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding-top:16px;border-top:1px solid #444653;}
.kpis b{display:block;font-family:'Space Grotesk',sans-serif;font-size:24px;line-height:30px;font-weight:600;font-variant-numeric:tabular-nums;}
.kpis span{font-size:13px;color:#C4C5D5;}
@media(min-width:1024px){.hero-t{font-size:36px;line-height:42px;letter-spacing:-.5px;}.kpis{grid-template-columns:repeat(4,1fr);}}

/* tabs */
.stTabs [data-baseweb="tab-list"]{display:inline-flex;width:fit-content;gap:4px;padding:4px;border-radius:9999px;background:var(--s-mid);border:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{height:auto;padding:8px 16px;border-radius:9999px;background:transparent;}
.stTabs [data-baseweb="tab"] p{font-size:13px;font-weight:600;color:var(--mute);margin:0;}
.stTabs [data-baseweb="tab"]:hover{background:#fff;}
.stTabs [aria-selected="true"]{background:var(--pri) !important;}
.stTabs [aria-selected="true"] p{color:#fff !important;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none;}

/* section headings, table, badges */
.h2{font-family:'Space Grotesk',sans-serif;font-size:24px;line-height:30px;font-weight:600;letter-spacing:-.25px;margin-top:8px;}
.sub{font-size:13px;line-height:18px;color:var(--mute);margin:4px 0 12px;}
.rowhead{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:12px;}
.count{font-size:11px;font-weight:600;letter-spacing:.3px;color:var(--mute);background:var(--s-low);border:1px solid var(--line);border-radius:9999px;padding:4px 12px;margin-bottom:12px;}
.tbl{overflow-x:auto;background:#fff;border:1px solid var(--line);border-radius:16px;margin-bottom:16px;}
.tbl table{width:100%;border-collapse:collapse;text-align:left;}
.tbl table th{text-align:left;padding:8px 12px;background:var(--s-low);border:0;border-bottom:1px solid var(--line);color:var(--mute);font-size:11px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;white-space:nowrap;}
.tbl table td{padding:8px 12px;border:0;border-top:1px solid var(--line);font-size:13px;color:var(--mute);white-space:nowrap;}
.tbl table tbody tr:first-child td{border-top:0;}
.tbl table tbody tr:hover td{background:var(--s-low);}
.tbl .r,.tbl table th.r{text-align:right;font-variant-numeric:tabular-nums;} .tbl .on{color:var(--ink);}
.tbl .mono{font-family:'Geist Mono',monospace;font-size:12px;font-weight:500;color:var(--pri);}
.tbl .why-c{white-space:normal;min-width:240px;}
.sc{display:flex;align-items:center;gap:8px;} .sc b{font-size:13px;color:var(--ink);}
.trk{width:64px;height:8px;border-radius:9999px;background:var(--s-mid);overflow:hidden;} .trk i{display:block;height:100%;border-radius:9999px;}
.badge{display:inline-flex;align-items:center;gap:4px;padding:4px 8px;border-radius:9999px;font-size:11px;font-weight:600;letter-spacing:.3px;}
.badge i{width:6px;height:6px;border-radius:50%;}
.stDownloadButton button{background:var(--pri);border:0;border-radius:8px;padding:8px 16px;}
.stDownloadButton button p{color:#fff;font-size:13px;font-weight:600;}
.stDownloadButton button:hover{background:var(--pri-h);border:0;}
.stDownloadButton button:focus-visible{outline:2px solid var(--pri);outline-offset:2px;}

/* panels, consumer detail, scoring */
[class*="st-key-panel_"]:not(.st-key-panel_slider){background:#fff;border:1px solid var(--line);border-radius:16px;padding:12px 16px;}
[data-baseweb="select"]>div{background:#fff;border-radius:8px;border-color:var(--line);}
.who{display:flex;align-items:center;gap:12px;flex-wrap:wrap;} .who b{font-family:'Space Grotesk',sans-serif;font-size:24px;font-weight:600;}
.big{font-family:'Space Grotesk',sans-serif;font-size:48px;font-weight:700;line-height:1;margin:12px 0 16px;font-variant-numeric:tabular-nums;}
.big span{font-family:'Geist',sans-serif;font-size:13px;font-weight:400;color:var(--mute);margin-left:8px;}
.wh{font-size:13px;font-weight:600;margin-bottom:6px;}
.wy{border-left:3px solid;padding:2px 0 2px 12px;margin-bottom:6px;font-size:13px;}
.mini{display:grid;grid-template-columns:1fr 1fr;gap:12px;border-top:1px solid var(--line);padding-top:12px;margin-top:12px;}
.mini b{display:block;font-size:16px;font-variant-numeric:tabular-nums;} .mini span{font-size:12px;color:var(--mute);}
.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:20px 24px;font-size:14px;line-height:20px;color:var(--mute);margin-bottom:16px;}
.card b{color:var(--ink);}
.card div{margin-bottom:8px;} .card div:last-child{margin-bottom:0;}
.dq{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;}
.dq div{background:var(--s-low);border:1px solid var(--line);border-radius:12px;padding:12px 16px;}
.dq b{display:block;font-family:'Space Grotesk',sans-serif;font-size:20px;font-weight:600;font-variant-numeric:tabular-nums;} .dq span{font-size:13px;color:var(--mute);}
</style>
""", unsafe_allow_html=True)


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


def train_model(features: pd.DataFrame, contamination: float):
    model = Pipeline([
        ("scale", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=250, contamination=contamination, random_state=42))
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


def badge(level):
    c, bg, fg = LEVEL[level]
    return f'<span class="badge" style="background:{bg};color:{fg}"><i style="background:{c}"></i>{level}</span>'


def heading(title, sub):
    return f'<div class="h2">{title}</div><div class="sub">{sub}</div>'


def queue_row(r):
    def cell(v, on):
        return f'<td class="r{" on" if on else ""}">{v}</td>'
    return ("<tr>"
            f'<td class="mono">{html.escape(r.consumer_id)}</td>'
            f'<td><div class="sc"><span class="trk"><i style="width:{r.risk_score:.0f}%;background:{LEVEL[r.risk_level][0]}"></i></span><b>{r.risk_score:.0f}</b></div></td>'
            f"<td>{badge(r.risk_level)}</td>"
            + cell(f"{r.anomaly_score:.0f}", True) + cell(f"{r.drop_pct:.0f}%", r.rule_drop)
            + cell(f"{r.zero_month_ratio * 100:.0f}%", r.rule_zero) + cell(f"{r.flatline_ratio * 100:.0f}%", r.rule_flatline)
            + cell(f"{r.bill_gap_pct:.0f}%", r.rule_bill_gap)
            + f'<td class="why-c">{html.escape(r.inspection_reason)}</td></tr>')


def style(fig, height=340):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=48, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Geist, sans-serif", color=INK, size=12),
        title=dict(font=dict(family="Space Grotesk, sans-serif", size=18), x=0, xanchor="left"),
        legend=dict(orientation="h", y=-0.22, title=None),
        hoverlabel=dict(bgcolor="#101828", font_color="#F1F0FA"))
    fig.update_xaxes(gridcolor="#EEEDF7", linecolor="#C4C5D5", zerolinecolor="#C4C5D5")
    fig.update_yaxes(gridcolor="#EEEDF7", linecolor="#C4C5D5", zerolinecolor="#C4C5D5")
    return fig


with st.sidebar:
    st.markdown('<div class="sb-h"><span class="material-symbols-outlined">electric_meter</span>'
                '<span>Data and screening</span></div>'
                '<div class="sb-p">Upload monthly meter records and tune the anomaly model cutoff.</div>',
                unsafe_allow_html=True)
    uploaded = st.file_uploader("Monthly consumer CSV", type=["csv"])
    with st.container(key="panel_slider"):
        contamination = st.slider("Expected anomaly fraction", 0.01, 0.25, 0.08, 0.01, format="%.2f")
    chips = "".join(f"<span>{c}</span>" for c in REQUIRED)
    st.markdown(f'<div class="req"><div class="req-h"><span class="material-symbols-outlined">schema</span>'
                f'Required columns</div><div class="chips">{chips}</div></div>', unsafe_allow_html=True)
    source = html.escape(uploaded.name) if uploaded else "Built-in sample data"
    st.markdown(f'<div class="sb-f"><i></i><span>{source} loaded • Decision-support prototype</span></div>',
                unsafe_allow_html=True)

try:
    raw = load_uploaded(uploaded)
    cleaned = clean_data(raw)
    if cleaned.empty:
        st.error("No valid rows remain after cleaning. Check for blank or negative values and try again.")
        st.stop()
    features = build_features(cleaned)
    # Train on the current data so uploaded datasets work without a stale model.
    scores = score_consumers(features, train_model(features, contamination))
except Exception as e:
    st.error(f"Could not process this file: {e}. Check the column names and values, then upload it again.")
    st.stop()

n = len(scores)
levels = scores["risk_level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
high = int(levels["High"])
short_hist = int((features["month_count"] < 6).sum())
months = cleaned["month"].nunique()

bar = "".join(f'<i style="flex:{int(v)};background:{RISK[k]}" title="{k}: {int(v)}"></i>' for k, v in levels.items() if v > 0)
keys = "".join(f'<span><i style="background:{RISK[k]}"></i>{k} {int(v):,} ({v / n * 100:.0f}%)</span>' for k, v in levels.items())
headline = (f"{high:,} of {n:,} consumers are high priority for inspection."
            if high else f"No consumers reached high priority across {n:,} screened.")
kpi_items = [(f"{len(cleaned):,}", "monthly records"), (f"{len(raw) - len(cleaned):,}", "rows removed in cleaning"),
             (f"{short_hist:,}", "consumers with under 6 months"), (f"{contamination:.0%}", "expected anomaly fraction")]
kpis = "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in kpi_items)

st.markdown(
    f'<div class="topbar"><span class="pill">GridWatch Screening</span>'
    f'<span class="meta">{n:,} consumers • {months}-month window</span></div>'
    f'<div class="hero"><div class="brand">GridWatch</div><div class="hero-t">{headline}</div>'
    '<p>Each consumer is ranked by an anomaly model and four plain rules. Work down the queue, then open a consumer to see their history.</p>'
    f'<div><div class="bar">{bar}</div><div class="keys">{keys}</div></div>'
    f'<div class="kpis">{kpis}</div></div>', unsafe_allow_html=True)

tab_queue, tab_portfolio, tab_detail, tab_scoring = st.tabs(
    ["Inspection queue", "Portfolio view", "Consumer detail", "How scoring works"])

with tab_queue:
    top10 = scores.head(10)
    shown = (f"Showing {len(top10)} of {high:,} high priority" if high >= len(top10)
             else f"{high:,} high priority in {n:,} consumers")
    heads = [("Consumer ID", ""), ("Risk score", ""), ("Priority", ""), ("Anomaly %ile", "r"), ("Drop %", "r"),
             ("Near-zero %", "r"), ("Flat readings %", "r"), ("Billing gap %", "r"), ("Reason for inspection", "")]
    thead = "".join(f'<th class="{c}">{h}</th>' for h, c in heads)
    body = "".join(queue_row(r) for r in top10.itertuples())
    st.markdown(
        '<div class="rowhead"><div>' + heading("Top 10 consumers for first inspection",
        "Highest risk score first. The last column says what triggered each ranking.") + f'</div><span class="count">{shown}</span></div>'
        f'<div class="tbl"><table><thead><tr>{thead}</tr></thead><tbody>{body}</tbody></table></div>',
        unsafe_allow_html=True)
    export = top10[["consumer_id", "risk_score", "risk_level", "anomaly_score", "drop_pct", "zero_month_ratio",
                    "flatline_ratio", "bill_gap_pct", "inspection_reason"]]
    st.download_button("Download inspection list", export.to_csv(index=False).encode("utf-8"),
                       "top_10_inspection_list.csv", "text/csv")

with tab_portfolio:
    st.markdown(heading("Portfolio risk distribution",
                f"Full {n:,}-consumer breakdown across High ({high:,}), Medium ({int(levels['Medium']):,}) "
                f"and Low ({int(levels['Low']):,}) priority tiers."), unsafe_allow_html=True)
    left, right = st.columns(2)
    order = {"risk_level": ["Low", "Medium", "High"]}
    with left, st.container(key="panel_hist"):
        fig = px.histogram(scores, x="risk_score", color="risk_level", nbins=20, color_discrete_map=RISK,
                           category_orders=order, labels={"risk_score": "Risk score", "risk_level": "Priority"},
                           title="Consumers by risk score")
        fig.update_layout(bargap=0.06, yaxis_title="Consumers")
        st.plotly_chart(style(fig), theme=None)
    with right, st.container(key="panel_scatter"):
        fig = px.scatter(scores.assign(size=scores["risk_score"] + 6), x="avg_units", y="drop_pct",
                         color="risk_level", size="size", size_max=15, hover_name="consumer_id",
                         color_discrete_map=RISK, category_orders=order,
                         labels={"avg_units": "Average monthly units", "drop_pct": "Recent drop %", "risk_level": "Priority"},
                         title="Average usage against recent drop")
        fig.update_traces(marker=dict(opacity=0.8, line=dict(width=0)))
        st.plotly_chart(style(fig), theme=None)

with tab_detail:
    title_slot = st.empty()
    selected = st.selectbox("Consumer ID", scores["consumer_id"].tolist(),
                            help="The list starts with the highest-risk consumer.")
    title_slot.markdown(heading(f"Consumer detail — {html.escape(str(selected))}",
                        f"{months}-month consumption, risk drivers and billing variance for the selected consumer."),
                        unsafe_allow_html=True)
    detail = cleaned[cleaned["consumer_id"] == selected].sort_values("month")
    row = scores[scores["consumer_id"] == selected].iloc[0]
    lvl = row["risk_level"]
    why = "".join(f'<div class="wy" style="border-color:{LEVEL[lvl][0]}">{html.escape(x)}</div>'
                  for x in row["inspection_reason"].split("; "))
    info, chart = st.columns([1, 2])
    with info, st.container(key="panel_info"):
        st.markdown(
            f'<div class="who"><b>{html.escape(str(selected))}</b>{badge(lvl)}</div>'
            f'<div class="big">{row["risk_score"]:.0f}<span>risk score out of 100</span></div>'
            f'<div class="wh">Why it ranks here</div>{why}'
            f'<div class="mini"><div><b>{row["avg_units"]:.0f}</b><span>average units</span></div>'
            f'<div><b>{row["last_units"]:.0f}</b><span>latest month units</span></div>'
            f'<div><b>{row["drop_pct"]:.1f}%</b><span>recent drop</span></div>'
            f'<div><b>{row["bill_gap_pct"]:.1f}%</b><span>billing gap</span></div></div>',
            unsafe_allow_html=True)
    with chart, st.container(key="panel_line"):
        fig = px.line(detail, x="month", y="units_consumed", markers=True,
                      labels={"month": "Month", "units_consumed": "Units"},
                      title=f"Monthly consumption for {selected}")
        fig.update_traces(line=dict(color="#00288E", width=2.5), marker=dict(size=7),
                          fill="tozeroy", fillcolor="rgba(30,64,175,.08)")
        fig.add_hline(y=row["avg_units"], line_dash="dot", line_color="#444653",
                      annotation_text="Average", annotation_position="top left")
        st.plotly_chart(style(fig, 360), theme=None)
    with st.expander("Monthly records"):
        records = "".join(l.strip() for l in detail.to_html(index=False, border=0, float_format="{:,.2f}".format).splitlines())
        st.markdown(f'<div class="tbl">{records}</div>', unsafe_allow_html=True)

with tab_scoring:
    st.markdown(heading("How scoring works",
                "Risk scores combine an unsupervised anomaly percentile with four deterministic rules."),
                unsafe_allow_html=True)
    st.markdown(
        '<div class="card">'
        '<div><b>Isolation Forest:</b> finds consumers whose combined features differ from the rest of the dataset. Each consumer gets an anomaly percentile.</div>'
        '<div><b>Rules:</b> recent consumption drop of 45% or more, near-zero consumption in 25% or more of months, flat meter readings in 20% or more of months, or average billing mismatch of 15% or more.</div>'
        '<div><b>Risk score:</b> 65% of the anomaly percentile plus 8.75 points for each triggered rule, capped at 100. Low is up to 39, Medium 40 to 69, High 70 and above.</div>'
        '<div><b>Before operational use:</b> the thresholds are illustrative. Validate them with utility experts, meter types, seasonality, tariff rules and confirmed inspection outcomes.</div>'
        '</div>', unsafe_allow_html=True)
    dq = [(f"{len(raw):,}", "rows before cleaning"), (f"{len(cleaned):,}", "rows after cleaning"),
          (f"{short_hist:,}", "consumers with under 6 months"), (f"{int(cleaned.isna().sum().sum()):,}", "missing values after cleaning")]
    st.markdown('<div class="dq">' + "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in dq) + "</div>",
                unsafe_allow_html=True)