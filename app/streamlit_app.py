"""
Streamlit App — Support Integrity Auditor
=============================================
Run with: streamlit run app/streamlit_app.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import torch
import joblib

from signal_rules import apply_rule_signal
from signal_resolution_time import resolution_time_severity
from signal_embedding import embedding_cluster_severity
from train_pipeline import MismatchClassifier, build_features
from evidence_dossier import generate_dossier

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")
SEVERITY_LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}
PRIORITY_MAP = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}

st.set_page_config(page_title="Support Integrity Auditor", page_icon="🔍", layout="wide")


@st.cache_resource
def load_model():
    config = joblib.load(f"{ARTIFACT_DIR}/model_config.joblib")
    artifacts = joblib.load(f"{ARTIFACT_DIR}/feature_artifacts.joblib")
    model = MismatchClassifier(input_dim=config["input_dim"])
    model.load_state_dict(torch.load(f"{ARTIFACT_DIR}/mismatch_classifier.pt"))
    model.eval()
    return model, artifacts, config["decision_threshold"]


def score_dataframe(df: pd.DataFrame, model, artifacts, threshold: float) -> pd.DataFrame:
    df = apply_rule_signal(df, text_col="Ticket_Description")
    df = resolution_time_severity(df)
    df = embedding_cluster_severity(df)
    df["inferred_severity"] = (
        (df["rule_severity"] + df["res_time_severity"] + df["embed_severity"]) / 3.0
    ).round().clip(0, 3).astype(int)
    df["inferred_severity_label"] = df["inferred_severity"].map(SEVERITY_LABELS)
    df["assigned_severity"] = df["Priority_Level"].map(PRIORITY_MAP)
    df["severity_delta"] = df["inferred_severity"] - df["assigned_severity"]
    df["mismatch_type"] = np.select(
        [df["severity_delta"] >= 2, df["severity_delta"] <= -2],
        ["Hidden Crisis", "False Alarm"], default="Consistent",
    )
    X, _ = build_features(df, fit=False, artifacts=artifacts)
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(X))).numpy()
    df["model_mismatch_probability"] = probs
    df["model_predicted_mismatch"] = (probs >= threshold).astype(int)
    return df


st.title("🔍 Support Integrity Auditor")
st.caption("Semantics-driven, self-supervised Priority Mismatch detection for CRM support tickets")

with st.expander("ℹ️ About this system", expanded=False):
    st.markdown("""
    This tool flags support tickets where the **human-assigned priority** conflicts with the
    ticket's **objective characteristics** (text, resolution time, semantic clustering).
    Every flagged ticket gets a structured, hallucination-free Evidence Dossier — every
    claim in it is traced directly back to a field in the original ticket, never generated
    freely by a language model.

    **Environment note:** pretrained transformer/embedding weights (DeBERTa, sentence-transformers)
    aren't downloadable in the build environment for this project (no Hugging Face Hub access),
    so this uses TF-IDF/SVD text representations and a from-scratch-trained classifier instead.
    See the README for details and the swap-in path to a fine-tuned transformer.
    """)

model, artifacts, threshold = load_model()

tab1, tab2 = st.tabs(["📋 Single Ticket", "📊 Batch Upload & Dashboard"])

with tab1:
    st.subheader("Audit a single ticket")
    col1, col2 = st.columns(2)
    with col1:
        subject = st.text_input("Ticket Subject", "Dashboard not loading")
        description = st.text_area("Ticket Description",
            "Hi Support, The dashboard is not loading any data, just a spinning wheel.", height=100)
        priority = st.selectbox("Assigned Priority", ["Low", "Medium", "High", "Critical"], index=0)
    with col2:
        channel = st.selectbox("Ticket Channel", ["Email", "Chat", "Web Form"])
        category = st.selectbox("Issue Category", ["Technical", "Billing", "Account", "General Inquiry", "Fraud"])
        resolution_time = st.number_input("Resolution Time (hours)", min_value=1, max_value=200, value=40)

    if st.button("Audit Ticket", type="primary"):
        row_df = pd.DataFrame([{
            "Ticket_ID": "MANUAL-0001", "Ticket_Subject": subject, "Ticket_Description": description,
            "Priority_Level": priority, "Ticket_Channel": channel, "Issue_Category": category,
            "Resolution_Time_Hours": resolution_time,
        }])
        scored = score_dataframe(row_df, model, artifacts, threshold)
        r = scored.iloc[0]

        c1, c2, c3 = st.columns(3)
        c1.metric("Model Verdict", "🚩 MISMATCH" if r["model_predicted_mismatch"] else "✅ Consistent")
        c2.metric("Mismatch Probability", f"{r['model_mismatch_probability']*100:.1f}%")
        c3.metric("Inferred Severity", r["inferred_severity_label"])

        if r["model_predicted_mismatch"]:
            st.subheader("Evidence Dossier")
            st.json(generate_dossier(r))
        else:
            st.success("No priority mismatch detected — assigned priority is consistent with objective ticket characteristics.")

with tab2:
    st.subheader("Batch audit via CSV upload")
    st.caption("Expected columns: Ticket_ID, Ticket_Subject, Ticket_Description, Priority_Level, Ticket_Channel, Issue_Category, Resolution_Time_Hours")
    uploaded = st.file_uploader("Upload ticket CSV", type=["csv"])

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        with st.spinner(f"Auditing {len(raw_df)} tickets..."):
            scored = score_dataframe(raw_df, model, artifacts, threshold)

        n_flagged = int(scored["model_predicted_mismatch"].sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Tickets", len(scored))
        c2.metric("Flagged Mismatches", n_flagged)
        c3.metric("Hidden Crisis (heuristic)", int((scored["mismatch_type"] == "Hidden Crisis").sum()))
        c4.metric("False Alarm (heuristic)", int((scored["mismatch_type"] == "False Alarm").sum()))

        st.markdown("### Priority Mismatch Dashboard")
        col1, col2 = st.columns(2)
        with col1:
            fig1 = px.histogram(scored, x="mismatch_type", color="mismatch_type",
                                 title="Distribution of Mismatch Types",
                                 color_discrete_map={"Consistent": "#4CAF50", "Hidden Crisis": "#E53935", "False Alarm": "#FB8C00"})
            st.plotly_chart(fig1, use_container_width=True)
        with col2:
            top_signals = pd.DataFrame({
                "signal": ["Escalation phrases", "Failure phrases", "Informational phrases"],
                "avg_count_in_flagged": [
                    scored.loc[scored["model_predicted_mismatch"] == 1, "rule_escalation_count"].mean(),
                    scored.loc[scored["model_predicted_mismatch"] == 1, "rule_failure_count"].mean(),
                    scored.loc[scored["model_predicted_mismatch"] == 1, "rule_informational_count"].mean(),
                ],
            })
            fig2 = px.bar(top_signals, x="signal", y="avg_count_in_flagged", title="Top Contributing Signals (Flagged Tickets)")
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### Severity Delta Heatmap — Category × Channel")
        heat = scored.pivot_table(index="Issue_Category", columns="Ticket_Channel",
                                   values="severity_delta", aggfunc="mean")
        fig3 = px.imshow(heat, text_auto=".2f", color_continuous_scale="RdBu_r", origin="lower",
                          title="Mean Severity Delta (positive = Hidden Crisis leaning, negative = False Alarm leaning)")
        st.plotly_chart(fig3, use_container_width=True)

        st.markdown("### Flagged Tickets")
        display_cols = ["Ticket_ID", "Priority_Level", "inferred_severity_label", "mismatch_type",
                         "model_mismatch_probability"]
        flagged_df = scored[scored["model_predicted_mismatch"] == 1][display_cols].sort_values(
            "model_mismatch_probability", ascending=False)
        st.dataframe(flagged_df, use_container_width=True)

        selected_ticket = st.selectbox("View full dossier for ticket:", flagged_df["Ticket_ID"].tolist()) if len(flagged_df) else None
        if selected_ticket:
            row = scored[scored["Ticket_ID"] == selected_ticket].iloc[0]
            st.json(generate_dossier(row))

        st.download_button("Download predictions CSV", scored.to_csv(index=False), "predictions.csv")
