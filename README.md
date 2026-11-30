# LoLDraft

An end-to-end League of Legends data project for studying how champion drafts
relate to early gold, objective control, comebacks, and victory.

## Project applications

- **Draft Analyzer** (`lol_collector/draft_analyzer/`): the current research
  application. It provides patch-aware, evidence-thresholded analysis of
  objectives, gold trajectories, comebacks, lane matchups, and composition
  indicators.
- **Draft Encoder** (`lol_collector/draft_encoder/`): the original neural draft
  encoder and training/evaluation workflow. It remains available as a safe
  baseline and ablation model, not the primary predictor.
- **Collector** (`lol_collector/`): an asynchronous, resumable Riot API pipeline
  for match metadata and timeline/event Parquet exports.

## Quick start: Draft Studio

Requirements: Python 3.11 (3.10–3.12 work; 3.13+ may lack PyTorch wheels) and
[Git LFS](https://git-lfs.com) for the datasets.

```bash
git lfs install && git lfs pull          # downloads ~410 MB of match data
uv venv --python 3.11 .venv              # or: python3.11 -m venv .venv
uv pip install -r requirements.txt       # or: .venv/bin/pip install -r requirements.txt
source .venv/bin/activate                # Windows: .venv\Scripts\activate

cd lol_collector/draft_analyzer
python app.py                            # → http://localhost:8765
```

`streamlit run app.py` also works locally; it wraps the same server.
`requirements-lock.txt` lists the exact versions the project was tested with.

If the app reports missing data, the Parquet files are still Git LFS pointer
files — run `git lfs pull`. To rebuild the analysis artifacts from the
processed Riot data:

```bash
python analysis.py --data-dir ../draft_encoder/data/processed_riot --output-dir analysis_output
```

The analyzer reports historical associations rather than guaranteed
predictions. It deduplicates side-swapped rows and exposes evidence size,
comparison breadth, confidence intervals, patch scope, objective state, and
partial-draft fallbacks.

See [lol_collector/draft_analyzer/README.md](lol_collector/draft_analyzer/README.md)
for the research question, architecture, and deployment notes.

## Collector

Create a local configuration from the ignored template:

```bash
cd lol_collector
cp config.example.yaml config.yaml       # PowerShell: Copy-Item config.example.yaml config.yaml
# Edit config.yaml locally with your Riot API key.
```

Run collector commands from `lol_collector/`:

```bash
python collect.py --stats
python collect.py --stage players
python collect.py --stage matches
python collect.py --stage metadata
python collect.py --stage timelines
```

The collector stores resumable SQLite state and downloaded Parquet data under
`lol_collector/data/`. Do not run multiple collector processes against the same
state database.

## Draft Encoder fallback

Run from `lol_collector/draft_encoder/`:

```bash
python prepare_riot_dataset.py --help
python train.py --config config/default.yaml --data-dir data/processed_riot
python train.py --config config/default.yaml --data-dir data/processed_riot --resume auto
python evaluate.py --checkpoint checkpoints/best.pt --data-dir data/processed_riot
streamlit run app.py
```

Training supports atomic recovery checkpoints, compatibility validation,
timestamped backups, and explicit resume. Checkpoints and evaluation outputs
are local artifacts and are excluded from Git.

Before changing the neural architecture, benchmark simple held-out baselines:

```bash
python benchmark_baselines.py \
  --data-dir ./data/processed_riot \
  --output ./eval_output_riot/baselines.json
```

The current shared-data benchmark shows that a champion-role logistic model
provides a stronger draft-only reference than the original neural result. This
project therefore treats the encoder as an ablation baseline and prioritizes
evidence-aware analysis over unsupported win-prediction claims.

Synthetic extrapolation is not used for final performance claims. Any future
structured predictive model must be regularized and evaluated against the
champion-role logistic reference before it can be considered for the
application.

## Original offline pipeline

The root scripts (`prepare_kaggle_data.py`, `extract_embeddings.py`,
`clustering.py`, `recommendation_engine.py`, and `dashboard.py`) support the
earlier Kaggle-based embedding, clustering, recommendation, and visualization
workflow. The current analyzer is the recommended entry point for the senior
project.

## Data and repository hygiene

Downloaded datasets, logs, SQLite state, model checkpoints, Parquet files,
evaluation outputs, and local credentials are excluded by `.gitignore`.
Never commit a Riot API key. Use `config.example.yaml` as the shareable
configuration template.

The shared `5mLoLGames/` CSV source data and the canonical processed Riot
Parquet artifacts are intentionally tracked with Git LFS so teammates can
clone the project with its reproducible data without putting large binaries in
normal Git history. Install Git LFS before cloning or pulling:

```bash
git lfs install
git lfs pull
```

## Automated Testing & Validation

Run the automated test suite from the repository root:

```bash
pytest -q tests/
```

The suite covers `DraftModel` (`MatchupSynergyBlock` and legacy checkpoint
compatibility), profile-based archetype clustering (`clustering.py`),
role-aware KNN pick/ban recommendations (`recommendation_engine.py`),
`draft_analyzer` deduplication and the Pick & Ban Advisor (`analysis.py`),
Phase 2a Voronoi macro trajectory probes (`macro_trajectory.py`), and the Draft
Studio engine and HTTP server (`tests/test_draft_studio.py`, synthetic data, a
few seconds).
