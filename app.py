"""Local dashboard for the Paderborn bearing experiment."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.models import classify, explain, locate, split
from src.signals import FS, LABELS, ROOT, features, read_mat, spectrum
from xgboost import XGBClassifier

st.set_page_config(page_title="Motor diagnostics", layout="wide")
st.markdown(
    """<style>.block-container{padding-top:2.6rem;max-width:1400px}
[data-testid="stMetric"]{padding:12px 16px;border:1px solid #dde4eb;border-radius:12px}
[data-testid="stMetricValue"]{font-size:1.55rem} h1{letter-spacing:-1.3px}</style>""",
    unsafe_allow_html=True,
)
teal = "#00796b"
orange = "#bc502b"


@st.cache_resource
def load(stamp):
    model = XGBClassifier()
    model.load_model(ROOT / "models/xgboost.json")
    df = pd.read_csv(ROOT / "data/features.csv")
    cols = split(df)[2]
    assert model.get_booster().feature_names == cols
    return model, df, cols


model, df, cols = load((ROOT / "models/xgboost.json").stat().st_mtime)
scores = pd.read_csv(ROOT / "reports/metrics.csv")
pred = pd.read_csv(ROOT / "reports/predictions.csv")
with st.sidebar:
    st.caption("CONDITION MONITORING   /   02")
    st.header("Recording")
    mode = st.radio("Source", ["Test examples", "Training examples", "Local MAT file"])
    if mode == "Local MAT file":
        file = st.file_uploader("Paderborn MAT • 64 kHz", type="mat")
        if file is None:
            st.info("Choose a local recording in the Paderborn format.")
            st.stop()
        try:
            if file.size > 25_000_000:
                raise ValueError("File too large")
            c, v, rpm = read_mat(file)
            x = pd.DataFrame([features(c, v, rpm)])[cols]
        except Exception:
            st.error(
                "Cannot read this recording. Check channel names, sample count and speed."
            )
            st.stop()
        ref = "Unknown"
        rec = file.name
    else:
        sub = df[df.split == ("test" if mode == "Test examples" else "train")]
        b = st.selectbox("Bearing ID", sorted(sub.bearing.unique()))
        point = st.selectbox("Operating point", sorted(sub.point.unique()), index=3)
        rec = f"{point}_{b}_1"
        row = sub[sub.record == rec]
        ref = row.condition.iloc[0]
        x = row[cols]
        example = ROOT / "data/examples" / (rec + ".npz")
        c = v = None
        rpm = float(row.rpm.iloc[0])
        if example.is_file():
            with np.load(example) as d:
                c, v = d["current"], d["vibration"]
        st.caption(
            "First repeat at each operating point. All repeats enter the evaluation."
        )
    st.divider()
    st.caption(
        "Paderborn University • KAt laboratory\n\nStudy only. The score cannot authorize maintenance, shutdown or continued operation."
    )

prob = model.predict_proba(x)[0]
winner = int(prob.argmax())
hybrid = locate(x, prob[None, :])[0]
score = 1 - float(prob[0])
st.caption("ELECTRIC DRIVES     /     PADERBORN BEARING DATA     /     64 kHz")
st.title("Motor condition monitor")
st.write(f"{rec}  ·  {rpm:,.0f} rpm  ·  Three-second analysis window")
for column, label, value in zip(
    st.columns(4),
    [
        "XGBoost fault score",
        "XGBoost class",
        "Envelope-assisted class",
        "Reference label",
    ],
    [f"{score:.1%}", LABELS[winner], LABELS[hybrid], ref],
):
    column.metric(label, value)
action = classify(prob)
message = {
    "Priority inspection": "Flag for a maintenance engineer to verify the signal and bearing condition.",
    "Routine monitoring": "Keep monitoring under the site maintenance plan. A low score cannot exclude damage.",
    "Review signal": "Repeat the measurement and compare it with a healthy reference at this load.",
}
st.info("**" + action + "**  ·  " + message[action])
if hybrid != winner:
    st.warning(
        "The two classifiers disagree on the race. Treat localization as uncertain."
    )
if ref != "Unknown" and LABELS[winner] != ref:
    st.warning(
        "The recorded label differs from the XGBoost prediction. This example is a classification error."
    )
tabs = st.tabs(["Signals", "Explanation", "Model evaluation", "Maintenance queue"])
with tabs[0]:
    sensor = st.radio("Sensor", ["Vibration", "Phase current"], horizontal=True)
    if v is None:
        prefix = "vibration_" if sensor == "Vibration" else "current_"
        bands = [k for k in cols if k.startswith(prefix) and k.endswith("_Hz")]
        reference = df[
            (df.split == "train") & (df.condition == "Healthy") & (df.point == point)
        ]
        names = [k[len(prefix) : -3].replace("_", "–") for k in bands]
        fig = go.Figure()
        fig.add_bar(
            x=names, y=x.iloc[0][bands].values, name="Recording", marker_color=teal
        )
        fig.add_bar(
            x=names,
            y=reference[bands].median().values,
            name="Healthy training median",
            marker_color=orange,
        )
        fig.update_layout(
            height=320,
            xaxis_title="Frequency band (Hz)",
            yaxis_title="Spectral norm / RMS",
            barmode="group",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Feature view at this operating point. Load a local MAT recording or run prepare.py for time traces and full spectra."
        )
    else:
        y = v if sensor == "Vibration" else c
        f, a = spectrum(y)
        chart = st.columns(2)

        def draw(col, xx, yy, xlabel, ylabel, color):
            fig = go.Figure(go.Scatter(x=xx, y=yy, line=dict(width=1.3, color=color)))
            fig.update_layout(
                height=300,
                xaxis_title=xlabel,
                yaxis_title=ylabel,
                margin=dict(l=12, r=15, t=15, b=10),
            )
            col.plotly_chart(fig, width="stretch")

        chart[0].markdown("**Waveform   /   first 50 ms**")
        draw(
            chart[0],
            np.arange(3200) * 1000 / FS,
            y[:3200],
            "Time (ms)",
            "Sensor amplitude",
            teal,
        )
        chart[1].markdown("**FFT   /   Hann window**")
        hi = 10000 if sensor == "Vibration" else 500
        # Peak-preserving bins keep high-frequency spikes visible at screen resolution.
        step = 15 if hi == 10000 else 1
        parts = a[: hi * 3].reshape(-1, step)
        ii = np.arange(len(parts)) * step + parts.argmax(1)
        draw(chart[1], f[ii], a[ii], "Frequency (Hz)", "Amplitude", orange)
    st.caption(
        "Speed-normalized vibration envelope peaks are extracted separately from the 2–12 kHz band."
    )
    st.dataframe(x.T.rename(columns={x.index[0]: "Feature value"}), height=190)
with tabs[1]:
    st.subheader("What drove the XGBoost decision?")
    st.write(
        "Native TreeSHAP contributions to the winning class margin. Positive values increase the raw margin. They are not probability changes."
    )
    shap = explain(model, x)[0, winner]
    vals = pd.Series(shap[:-1], index=cols)
    top = vals.loc[vals.abs().nlargest(10).index][::-1]
    fig = go.Figure(
        go.Bar(
            x=top,
            y=top.index,
            orientation="h",
            marker_color=[teal if z >= 0 else orange for z in top],
        )
    )
    fig.update_layout(
        height=325, margin=dict(t=8, b=22), xaxis_title="Contribution to class margin"
    )
    st.plotly_chart(fig, width="stretch")
    st.write(
        f"Bias {shap[-1]:.3f} + all contributions {vals.sum():.3f} = margin {shap.sum():.3f}."
    )
    st.write(
        "The separate envelope rule compares peaks near 3.05 and 4.95 times shaft frequency when XGBoost predicts damage. These are approximate orders for this study."
    )
    st.dataframe(
        pd.DataFrame({"Class": LABELS, "XGBoost model score": prob}), hide_index=True
    )
with tabs[2]:
    st.subheader("Performance on unseen bearings")
    st.write(
        "Six bearings for training and three for testing. Each test class has one bearing with 80 repeated measurements. These observations are correlated."
    )
    st.dataframe(scores.round(4), hide_index=True, width="stretch")
    name = st.selectbox("Confusion matrix", scores.model.tolist(), index=1)
    q = pred[pred.model == name]
    cm = pd.crosstab(q.condition, q.predicted).reindex(
        index=LABELS, columns=LABELS, fill_value=0
    )
    fig = go.Figure(
        go.Heatmap(
            z=cm.values,
            x=LABELS,
            y=LABELS,
            colorscale=[[0, "#f0f6f6"], [1, "#00796b"]],
            showscale=False,
            text=cm.values,
            texttemplate="%{text}",
            zmin=0,
            zmax=80,
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(t=10, b=20),
        xaxis_title="Predicted",
        yaxis_title="Reference",
        yaxis_autorange="reversed",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Fault recall treats either damaged class as a positive. The three-class accuracy also requires the correct race."
    )
    st.download_button(
        "Export model comparison", scores.to_csv(index=False), "metrics.csv"
    )
with tabs[3]:
    st.write(
        "Review of test recordings ranked by XGBoost damage score. Thresholds of 0.35 and 0.80 are illustrative and uncalibrated."
    )
    q = pred[pred.model == "XGBoost"].sort_values("fault_score", ascending=False)
    if st.checkbox("Only faults classified as healthy"):
        q = q[q.missed_fault]
    st.dataframe(q.drop(columns=["model"]), hide_index=True, width="stretch")
    st.download_button(
        "Export this queue", q.to_csv(index=False), "maintenance_queue.csv"
    )
