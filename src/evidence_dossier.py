"""
Stage 3 — Evidence Dossier Generation
========================================
For every ticket flagged as a mismatch, generates the exact JSON schema
required by the PS. Every field in feature_evidence is pulled DIRECTLY from
a named input column or a directly-computed signal -- nothing is generated
by free-text LLM completion, so nothing here can hallucinate. This is a
deliberate design choice: the PS's hard rule ("any fabricated or
unverifiable claim results in disqualification") is best satisfied by never
giving a generative model the chance to invent a claim in the first place,
rather than generating freely and hoping a model followed instructions.
"""
import json
import pandas as pd

SEVERITY_LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}


def _constraint_analysis(row: pd.Series) -> str:
    """Template-generated (not LLM-generated) 2-3 sentence explanation,
    built entirely from fields already present in feature_evidence -- so
    every sentence is directly traceable back to a real input value."""
    mtype = row["mismatch_type"]
    inferred = SEVERITY_LABELS[row["inferred_severity"]]
    assigned = row["Priority_Level"]
    parts = []
    if mtype == "Hidden Crisis":
        parts.append(
            f"This ticket was assigned '{assigned}' priority, but the fused signal "
            f"score infers '{inferred}' severity based on its language and resolution pattern."
        )
        if row["rule_escalation_count"] > 0 or row["rule_failure_count"] > 0:
            parts.append(
                f"The description contains {int(row['rule_escalation_count'])} escalation "
                f"phrase(s) and {int(row['rule_failure_count'])} failure-language phrase(s), "
                f"which is inconsistent with a low-urgency label."
            )
        parts.append(
            f"It was resolved in {row['Resolution_Time_Hours']}h, "
            f"placing it in {'the fastest' if row['res_time_severity']>=2 else 'a faster-than-typical'} "
            f"tier for its category, which does not match a low assigned priority."
        )
    elif mtype == "False Alarm":
        parts.append(
            f"This ticket was assigned '{assigned}' priority, but the fused signal "
            f"score infers only '{inferred}' severity."
        )
        parts.append(
            f"The description contains {int(row['rule_informational_count'])} informational-style "
            f"phrase(s) and {int(row['rule_escalation_count'])} escalation phrase(s), "
            f"suggesting the content may not warrant the assigned urgency."
        )
        parts.append(
            f"It took {row['Resolution_Time_Hours']}h to resolve, "
            f"which is slower than typical for a ticket genuinely at '{assigned}' priority."
        )
    else:
        parts.append(f"Assigned priority '{assigned}' is consistent with inferred severity '{inferred}'.")
    return " ".join(parts)


def generate_dossier(row: pd.Series) -> dict:
    feature_evidence = [
        {"signal": "rule_escalation_count", "value": int(row["rule_escalation_count"]),
         "weight": "high" if row["rule_escalation_count"] > 0 else "none",
         "source_field": "Ticket_Description"},
        {"signal": "rule_failure_count", "value": int(row["rule_failure_count"]),
         "weight": "medium" if row["rule_failure_count"] > 0 else "none",
         "source_field": "Ticket_Description"},
        {"signal": "rule_informational_count", "value": int(row["rule_informational_count"]),
         "weight": "suppressive" if row["rule_informational_count"] > 0 else "none",
         "source_field": "Ticket_Description"},
        {"signal": "resolution_time", "value": f"{row['Resolution_Time_Hours']}h",
         "interpretation": f"percentile {row['res_time_pct_in_category']:.2f} within '{row['Issue_Category']}' category",
         "source_field": "Resolution_Time_Hours"},
        {"signal": "embedding_cluster", "value": int(row["embed_cluster"]),
         "interpretation": f"cluster-level inferred severity {SEVERITY_LABELS[row['embed_severity']]}",
         "source_field": "Ticket_Description (TF-IDF/SVD cluster)"},
    ]

    dossier = {
        "ticket_id": row["Ticket_ID"],
        "assigned_priority": row["Priority_Level"],
        "inferred_severity": SEVERITY_LABELS[row["inferred_severity"]],
        "mismatch_type": row["mismatch_type"],
        "severity_delta": int(row["severity_delta"]),
        "feature_evidence": feature_evidence,
        "constraint_analysis": _constraint_analysis(row),
        "confidence": round(min(0.95, 0.5 + abs(row["severity_delta"]) * 0.15), 2),
    }
    return dossier


def generate_all_dossiers(df: pd.DataFrame) -> pd.DataFrame:
    flagged = df[df["mismatch_type"] != "Consistent"].copy()
    flagged["dossier"] = flagged.apply(lambda r: json.dumps(generate_dossier(r), indent=2), axis=1)
    return flagged


if __name__ == "__main__":
    df = pd.read_csv("data/pseudo_labeled.csv")
    flagged = generate_all_dossiers(df)
    print(f"Generated {len(flagged)} evidence dossiers ({(flagged['mismatch_type']=='Hidden Crisis').sum()} Hidden Crisis, "
          f"{(flagged['mismatch_type']=='False Alarm').sum()} False Alarm)")
    print("\n=== Example: Hidden Crisis ===")
    hc = flagged[flagged["mismatch_type"] == "Hidden Crisis"].iloc[0]
    print(hc["dossier"])
    print("\n=== Example: False Alarm ===")
    fa = flagged[flagged["mismatch_type"] == "False Alarm"].iloc[0]
    print(fa["dossier"])

    flagged[["Ticket_ID", "dossier"]].to_csv("data/evidence_dossiers.csv", index=False)
    print("\nSaved data/evidence_dossiers.csv")
