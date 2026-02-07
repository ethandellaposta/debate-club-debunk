# Discord Politics Dashboard

This repo builds:
- **Source credibility / bias calibration** (domain-level, author-level, weekly trends)
- **Affective polarization** (outgroup vs ingroup negativity proxy)
- **Interaction graph** (reply/mention centrality + communities)
- A **single-file HTML dashboard** (`outputs/dashboard_grid.html`)

> “Factual correctness” is a **proxy** based on factual-reporting ratings of *domains shared*.
> It does **not** claim-check each message.

## Inputs

Put these DiscordChatExporter CSVs in `data/raw/`:
- `messages.csv`
- `embeds.csv`
- `reactions.csv`
- `attachments.csv`

The repo includes a small MBFC-derived snapshot in `data/mbfc/mbfc_bias_factual.csv`.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=src python scripts/run_pipeline.py --input-dir data/raw --output-dir outputs
# open outputs/dashboard_grid.html

# see all options
PYTHONPATH=src python scripts/run_pipeline.py --help
```

### Optional flags

- **`--seed-labels path/to/seed_labels.csv`**
  - CSV columns: `author`, `alignment_score` (recommended range `[-1, 1]`)
  - Used as *seed ideology labels* (`seed_ideology`) to train the text-based alignment model.
  - The output `alignment_score` is a blend of:
    - Link-based proxy (`alignment_score_model`, derived from shared-domain bias)
    - Text-based inference (`alignment_score_text`, when enough political text is present)

- **`--fetch-web`**
  - Fetches (HTTP) a small number of linked pages per domain, extracts text, and caches it under `outputs/web_cache/`.
  - Domain calibration for previously uncalibrated domains can be **inferred** via TF-IDF similarity to MBFC-calibrated domains.
  - When `--fetch-web` is *not* set, the pipeline **will not make network requests**, but it will still use any existing cached pages if present.

- **`--template templates/dashboard_grid`**
  - Path to the dashboard template directory.

- **`--dashboard-out outputs/dashboard_grid.html`**
  - Output path for the dashboard HTML.

## Templates

The dashboard template is now componentized under `templates/dashboard_grid/` (sections, scripts, styles). The pipeline assembles and minifies it into a single HTML file at `outputs/dashboard_grid.html`.

## Outputs

- `outputs/domain_calibration.csv`
- `outputs/author_source_calibration.csv`
- `outputs/weekly_news_source_trends.csv`
- `outputs/weekly_affective_polarization.csv`
- `outputs/author_profiles_nextlevel_bias_polarization.csv`
- `outputs/author_profiles_scored.csv`
- `outputs/dashboard_grid.html`
- `outputs/authors/*.html` (per-author drilldown pages)
- `outputs/web_cache/*.json` (only populated/updated when `--fetch-web` is used; otherwise reused if already present)
