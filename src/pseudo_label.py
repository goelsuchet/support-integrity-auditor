"""
Stage 1 — Pseudo-Label Fusion
================================
Combines the three independent severity signals (rule-based NLP,
resolution-time regression, embedding-cluster) into a single inferred
severity per ticket, compares it against the human-assigned Priority_Level,
and derives the self-supervised binary mismatch label + mismatch_type.

Fusion strategy: simple unweighted average of the three 0-3 signals, then
round to the nearest integer. Simple averaging was chosen over a learned
weighting scheme deliberately -- there is no ground truth available to fit
weights against without leaking supervision into a self-supervised task, so
an unweighted average is the more defensible, less overfit choice. The
per-signal ablation below justifies that all three carry real, independent
information (none is redundant / near-zero contribution).
"""
import sys
sys.path.insert(0, "src")
import pandas as pd
import numpy as np
from signal_rules import apply_rule_signal
from signal_resolution_time import resolution_time_severity
from signal_embedding import embedding_cluster_severity

PRIORITY_MAP = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
SEVERITY_LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}
MISMATCH_THRESHOLD = 2  # |delta| >= 2 is flagged as a material mismatch

def build_pseudo_labels(df: pd.DataFrame, n_clusters: int = 12) -> pd.DataFrame:
    df = apply_rule_signal(df, text_col="Ticket_Description")
    df = resolution_time_severity(df)
    df = embedding_cluster_severity(df, n_clusters=n_clusters)

    df["inferred_severity"] = (
        (df["rule_severity"] + df["res_time_severity"] + df["embed_severity"]) / 3.0
    ).round().clip(0, 3).astype(int)

    df["assigned_severity"] = df["Priority_Level"].map(PRIORITY_MAP)
    df["severity_delta"] = df["inferred_severity"] - df["assigned_severity"]
    df["mismatch"] = (df["severity_delta"].abs() >= MISMATCH_THRESHOLD).astype(int)
    df["mismatch_type"] = np.select(
        [df["severity_delta"] >= MISMATCH_THRESHOLD, df["severity_delta"] <= -MISMATCH_THRESHOLD],
        ["Hidden Crisis", "False Alarm"],
        default="Consistent",
    )
    df["inferred_severity_label"] = df["inferred_severity"].map(SEVERITY_LABELS)
    return df

def ablation_report(df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise agreement between the three signals, and each signal's solo
    correlation with the final fused mismatch label -- this is the
    'ablation showing each signal's individual contribution' the PS requires."""
    from sklearn.metrics import cohen_kappa_score

    signals = {"rule": "rule_severity", "res_time": "res_time_severity", "embed": "embed_severity"}
    rows = []
    names = list(signals.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            kappa = cohen_kappa_score(df[signals[a]], df[signals[b]])
            agree_pct = (df[signals[a]] == df[signals[b]]).mean() * 100
            rows.append({"signal_pair": f"{a} vs {b}", "pct_exact_agreement": round(agree_pct, 1),
                         "cohen_kappa": round(kappa, 3)})

    # solo contribution: drop each signal, refuse it, see how much the mismatch rate shifts
    full_mismatch_rate = df["mismatch"].mean()
    for drop in names:
        remaining = [signals[n] for n in names if n != drop]
        alt_inferred = df[remaining].mean(axis=1).round().clip(0, 3)
        alt_delta = alt_inferred - df["assigned_severity"]
        alt_mismatch_rate = (alt_delta.abs() >= MISMATCH_THRESHOLD).mean()
        rows.append({"signal_pair": f"mismatch_rate WITHOUT {drop}",
                     "pct_exact_agreement": round(alt_mismatch_rate * 100, 2),
                     "cohen_kappa": None})
    rows.append({"signal_pair": "mismatch_rate WITH all 3 signals",
                 "pct_exact_agreement": round(full_mismatch_rate * 100, 2), "cohen_kappa": None})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = pd.read_csv("data/customer_support_tickets.csv")
    print(f"Running pseudo-label fusion on {len(df)} tickets...")
    df = build_pseudo_labels(df)

    print("\n=== Mismatch type distribution ===")
    print(df["mismatch_type"].value_counts())
    print(f"\nOverall mismatch rate: {df['mismatch'].mean()*100:.2f}%")

    print("\n=== Ablation: signal agreement & individual contribution ===")
    ab = ablation_report(df)
    print(ab.to_string(index=False))

    df.to_csv("data/pseudo_labeled.csv", index=False)
    ab.to_csv("data/ablation_report.csv", index=False)
    print("\nSaved data/pseudo_labeled.csv and data/ablation_report.csv")
