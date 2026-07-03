"""
Stage 1a — Rule-Based NLP Feature Signal
==========================================
Infers a severity score (0=Low .. 3=Critical) purely from ticket text,
using keyword density, negation detection, and escalation-phrase matching.
No external model or API call — fully deterministic and traceable, which
also makes this signal free to compute on 20k+ rows.
"""
import re
import pandas as pd
import numpy as np

# Escalation / crisis language — strongest severity signal
ESCALATION_PHRASES = [
    r"\burgent(ly)?\b", r"\bimmediately\b", r"\basap\b", r"\bcritical\b",
    r"\bemergency\b", r"\bcompletely (broken|down|unusable)\b",
    r"\bsecurity breach\b", r"\bunauthorized (access|charge|transaction)\b",
    r"\bfraud(ulent)?\b", r"\bdata (loss|lost|breach)\b", r"\bhacked\b",
    r"\bcannot access\b", r"\bcan'?t access\b", r"\blocked out\b",
    r"\bdown for\b", r"\bnot working at all\b", r"\bcompletely fail(ed|ing)?\b",
]

# Moderate-severity functional-failure language
FAILURE_PHRASES = [
    r"\bcrash(es|ed|ing)?\b", r"\berror\b", r"\bfail(s|ed|ing)?\b",
    r"\bnot working\b", r"\bbroken\b", r"\bissue\b", r"\bproblem\b",
    r"\bnot loading\b", r"\bnot syncing\b", r"\bkeeps failing\b",
    r"\bspinning wheel\b", r"\bstuck\b", r"\bfrozen\b", r"\btimeout\b",
]

# Low-severity / informational language
INFORMATIONAL_PHRASES = [
    r"\bhow do i\b", r"\bwhere is\b", r"\bwhat is\b", r"\bwhen will\b",
    r"\bwondering\b", r"\bquestion about\b", r"\bhow can i\b",
    r"\bcould you (tell|explain)\b", r"\bwant(ed)? to (know|cancel|ask)\b",
    r"\bupgrade to\b", r"\bheadquarters\b", r"\bhours of operation\b",
]

NEGATION_MARKERS = [r"\bnot\b", r"\bnever\b", r"\bcannot\b", r"\bcan'?t\b",
                     r"\bwon'?t\b", r"\bdoesn'?t\b", r"\bisn'?t\b", r"\bno longer\b"]

def _count_matches(text: str, patterns: list) -> int:
    text = text.lower()
    return sum(len(re.findall(p, text)) for p in patterns)

def rule_based_severity(text: str) -> dict:
    """Returns a dict with raw signal counts and a 0-3 severity score."""
    text = str(text)
    escalation = _count_matches(text, ESCALATION_PHRASES)
    failure = _count_matches(text, FAILURE_PHRASES)
    informational = _count_matches(text, INFORMATIONAL_PHRASES)
    negation = _count_matches(text, NEGATION_MARKERS)

    # Weighted score: escalation phrases dominate, negation amplifies failure language,
    # informational phrases suppress the score toward Low.
    raw_score = (escalation * 3.0) + (failure * 1.5) + (negation * 0.5) - (informational * 1.5)

    if raw_score >= 3.5:
        severity = 3  # Critical
    elif raw_score >= 1.5:
        severity = 2  # High
    elif raw_score >= 0.25:
        severity = 1  # Medium
    else:
        severity = 0  # Low

    return {
        "rule_escalation_count": escalation,
        "rule_failure_count": failure,
        "rule_informational_count": informational,
        "rule_negation_count": negation,
        "rule_raw_score": raw_score,
        "rule_severity": severity,
    }

def apply_rule_signal(df: pd.DataFrame, text_col: str = "Ticket_Description") -> pd.DataFrame:
    results = df[text_col].apply(rule_based_severity).apply(pd.Series)
    return pd.concat([df.reset_index(drop=True), results.reset_index(drop=True)], axis=1)

if __name__ == "__main__":
    df = pd.read_csv("data/customer_support_tickets.csv")
    df = apply_rule_signal(df)
    print(df[["Ticket_Description", "rule_severity", "rule_raw_score"]].head(10).to_string())
    print("\nSeverity distribution from rule signal:")
    print(df["rule_severity"].value_counts().sort_index())
