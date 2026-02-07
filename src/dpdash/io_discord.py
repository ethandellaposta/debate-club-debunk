from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
from pathlib import Path

@dataclass
class DiscordExport:
    messages: pd.DataFrame
    embeds: pd.DataFrame
    reactions: pd.DataFrame
    attachments: pd.DataFrame

def load_export(input_dir: str | Path) -> DiscordExport:
    d = Path(input_dir)
    messages = pd.read_csv(d / "messages.csv")
    embeds = pd.read_csv(d / "embeds.csv")
    reactions = pd.read_csv(d / "reactions.csv")
    attachments = pd.read_csv(d / "attachments.csv")

    for df in [messages, embeds, reactions, attachments]:
        if "timestamp_iso" in df.columns:
            df["timestamp_iso"] = pd.to_datetime(df["timestamp_iso"], errors="coerce")

    return DiscordExport(messages=messages, embeds=embeds, reactions=reactions, attachments=attachments)
