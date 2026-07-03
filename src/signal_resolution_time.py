"""
Stage 1b — Resolution-Time Regression Signal
==============================================
Hypothesis (verified against this dataset — see ablation in README):
tickets agents treat as more urgent get resolved faster. We compute each
ticket's resolution-time percentile *within its own Issue_Category* (so a
"Technical" ticket is only compared against other "Technical" tickets, not
penalized just for belonging to a category that's slower on average), then
invert it: faster relative resolution -> higher inferred severity.
"""
import pandas as pd
import numpy as np

def resolution_time_severity(df: pd.DataFrame,
                              time_col: str = "Resolution_Time_Hours",
                              group_col: str = "Issue_Category") -> pd.DataFrame:
    df = df.copy()
    # percentile rank within category: 0 = fastest resolved, 1 = slowest resolved
    df["res_time_pct_in_category"] = df.groupby(group_col)[time_col].rank(pct=True)
    # invert: fastest (pct near 0) -> severity near 3 (Critical)
    inv = 1 - df["res_time_pct_in_category"]
    df["res_time_severity"] = pd.cut(
        inv, bins=[-0.01, 0.25, 0.5, 0.75, 1.0], labels=[0, 1, 2, 3]
    ).astype(int)
    return df

if __name__ == "__main__":
    df = pd.read_csv("data/customer_support_tickets.csv")
    df = resolution_time_severity(df)
    print(df[["Issue_Category", "Resolution_Time_Hours", "res_time_pct_in_category", "res_time_severity"]].head(10))
    print("\nSeverity distribution from resolution-time signal:")
    print(df["res_time_severity"].value_counts().sort_index())
    print("\nCross-check against ACTUAL assigned Priority_Level (validates the hypothesis):")
    print(df.groupby("Priority_Level")["res_time_severity"].mean().sort_values())
