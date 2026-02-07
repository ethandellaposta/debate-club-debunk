from __future__ import annotations
import pandas as pd
from pathlib import Path

BIAS_TO_SCORE = {
    "left": -1.0,
    "left-center": -0.5,
    "neutral": 0.0,
    "center": 0.0,
    "right-center": 0.5,
    "right": 1.0,
}

FACT_TO_SCORE = {
    "low": 0.0,
    "mixed": 0.5,
    "medium": 0.5,
    "high": 1.0,
}

def load_mbfc(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"source":"domain", "factual_reporting":"factual_label", "bias":"bias_label"})
    df["domain"] = df["domain"].astype(str).str.lower().str.replace(r"^www\.", "", regex=True)
    df["bias_label"] = df["bias_label"].astype(str).str.lower()
    df["factual_label"] = df["factual_label"].astype(str).str.lower()
    df["bias_score"] = df["bias_label"].map(BIAS_TO_SCORE)
    df["factual_score"] = df["factual_label"].map(FACT_TO_SCORE)
    df["is_calibrated"] = df["bias_score"].notna() & df["factual_score"].notna()
    df["credibility_label"] = df["factual_label"]
    return df[["domain","bias_label","factual_label","credibility_label","bias_score","factual_score","is_calibrated"]]
