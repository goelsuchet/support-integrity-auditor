"""
predict.py — Standalone Inference Script
============================================
Accepts a CSV of tickets (same schema as customer_support_tickets.csv) and
outputs, for each ticket: the pseudo-inferred severity, the trained
classifier's mismatch prediction + probability, and a full evidence dossier
for anything flagged.

Usage:
    python predict.py --input path/to/tickets.csv --output predictions.csv
"""
import sys
sys.path.insert(0, "src")
import argparse
import json
import numpy as np
import pandas as pd
import torch
import joblib

from signal_rules import apply_rule_signal
from signal_resolution_time import resolution_time_severity
from signal_embedding import embedding_cluster_severity
from train_pipeline import MismatchClassifier, build_features
from evidence_dossier import generate_dossier

ARTIFACT_DIR = "artifacts"


def load_model():
    config = joblib.load(f"{ARTIFACT_DIR}/model_config.joblib")
    artifacts = joblib.load(f"{ARTIFACT_DIR}/feature_artifacts.joblib")
    model = MismatchClassifier(input_dim=config["input_dim"])
    model.load_state_dict(torch.load(f"{ARTIFACT_DIR}/mismatch_classifier.pt"))
    model.eval()
    return model, artifacts, config["decision_threshold"]


def run_inference(df: pd.DataFrame) -> pd.DataFrame:
    # Stage 1: pseudo-signal features (needed both for the dossier AND as
    # a sanity cross-check against the trained classifier's own prediction)
    df = apply_rule_signal(df, text_col="Ticket_Description")
    df = resolution_time_severity(df)
    df = embedding_cluster_severity(df)
    df["inferred_severity"] = (
        (df["rule_severity"] + df["res_time_severity"] + df["embed_severity"]) / 3.0
    ).round().clip(0, 3).astype(int)
    df["inferred_severity_label"] = df["inferred_severity"].map({0: "Low", 1: "Medium", 2: "High", 3: "Critical"})

    priority_map = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
    df["assigned_severity"] = df["Priority_Level"].map(priority_map)
    df["severity_delta"] = df["inferred_severity"] - df["assigned_severity"]
    df["mismatch_type"] = np.select(
        [df["severity_delta"] >= 2, df["severity_delta"] <= -2],
        ["Hidden Crisis", "False Alarm"], default="Consistent",
    )

    # Stage 2: trained classifier prediction (the actual model artifact,
    # not just the heuristic fusion rule -- this is what generalizes to
    # tickets outside the exact fusion-rule boundary conditions)
    model, artifacts, threshold = load_model()
    X, _ = build_features(df, fit=False, artifacts=artifacts)
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(X))).numpy()
    df["model_mismatch_probability"] = probs
    df["model_predicted_mismatch"] = (probs >= threshold).astype(int)

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output", default="predictions.csv", help="Path to output CSV")
    parser.add_argument("--dossiers_output", default="dossiers.json", help="Path to output dossiers JSON")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = run_inference(df)

    dossiers = {}
    flagged = df[df["model_predicted_mismatch"] == 1]
    for _, row in flagged.iterrows():
        dossiers[row["Ticket_ID"]] = generate_dossier(row)

    out_cols = ["Ticket_ID", "Priority_Level", "inferred_severity_label", "mismatch_type",
                "model_mismatch_probability", "model_predicted_mismatch"]
    df[out_cols].to_csv(args.output, index=False)
    with open(args.dossiers_output, "w") as f:
        json.dump(dossiers, f, indent=2)

    print(f"Processed {len(df)} tickets. Model flagged {flagged.shape[0]} as mismatches.")
    print(f"Predictions saved to {args.output}")
    print(f"Evidence dossiers ({len(dossiers)}) saved to {args.dossiers_output}")


if __name__ == "__main__":
    main()
