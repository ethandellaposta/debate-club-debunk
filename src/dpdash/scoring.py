from __future__ import annotations
import numpy as np
import pandas as pd

def compute_factual_correctness_proxy(authors: pd.DataFrame) -> pd.DataFrame:
    a = authors.copy()
    for col, default in [
        ("link_shares", 0),
        ("calibrated_share_rate", 0.0),
        ("mean_factual_score", np.nan),
        ("low_factual_rate", 0.0),
    ]:
        if col not in a.columns:
            a[col] = default

    a["link_shares"] = pd.to_numeric(a["link_shares"], errors="coerce").fillna(0)
    a["calibrated_share_rate"] = pd.to_numeric(a["calibrated_share_rate"], errors="coerce").fillna(0.0).clip(0,1)
    a["mean_factual_score"] = pd.to_numeric(a["mean_factual_score"], errors="coerce")
    a["low_factual_rate"] = pd.to_numeric(a["low_factual_rate"], errors="coerce").fillna(0.0).clip(0,1)

    a["calibrated_links_est"] = (a["link_shares"] * a["calibrated_share_rate"]).round().astype(int)

    base = a["mean_factual_score"].fillna(0.5).clip(0,1)
    cov = a["calibrated_share_rate"]
    low = a["low_factual_rate"]

    score01 = (base * (0.70 + 0.30 * cov)) * (1.0 - 0.35 * low)
    score01 = score01.clip(0,1)
    a["factual_correctness_score"] = (score01 * 100).round(1)

    n_cal = a["calibrated_links_est"].astype(float)
    conf = (np.log1p(n_cal) / np.log1p(50.0)).clip(0,1)

    def label(n: int) -> str:
        if n <= 0: return "None"
        if n < 10: return "Low"
        if n < 30: return "Medium"
        return "High"

    a["factual_confidence"] = (conf * 100).round(0).astype(int)
    a["factual_confidence_label"] = a["calibrated_links_est"].map(label)

    no_links = a["link_shares"] <= 0
    a.loc[no_links, "factual_correctness_score"] = np.nan
    a.loc[no_links, "factual_confidence"] = 0
    a.loc[no_links, "factual_confidence_label"] = "None"
    a.loc[no_links, "calibrated_links_est"] = 0

    return a
