#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dpdash.io_discord import load_export
from dpdash.pipeline import run, build_dashboard

def main():
    ap = argparse.ArgumentParser(description="Build Discord politics dashboard artifacts.")
    ap.add_argument("--input-dir", default="data/raw", help="Directory containing DiscordChatExporter CSVs")
    ap.add_argument("--output-dir", default="outputs", help="Where to write outputs")
    ap.add_argument("--mbfc", default="data/mbfc/mbfc_bias_factual.csv", help="MBFC-derived domain ratings CSV")
    ap.add_argument("--seed-labels", default=None, help="CSV with columns: author, alignment_score")
    ap.add_argument("--fetch-web", action="store_true", help="Fetch linked web pages and cache extracted text")
    ap.add_argument("--template", default="templates/dashboard_grid", help="Dashboard HTML template path")
    ap.add_argument("--dashboard-out", default="outputs/dashboard_grid.html", help="Dashboard output HTML path")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    mbfc_path = Path(args.mbfc)
    seed_labels_path = Path(args.seed_labels) if args.seed_labels else None
    template_path = Path(args.template)
    dashboard_out = Path(args.dashboard_out)

    exp = load_export(input_dir)
    run(exp.messages, exp.embeds, mbfc_path=mbfc_path, output_dir=output_dir, seed_labels_path=seed_labels_path, fetch_web=bool(args.fetch_web))
    build_dashboard(output_dir=output_dir, template_path=template_path, out_html=dashboard_out, messages_path=(input_dir/"messages.csv"))

    print(f"Wrote dashboard: {dashboard_out}")
    print(f"Wrote outputs under: {output_dir}")

if __name__ == "__main__":
    main()
