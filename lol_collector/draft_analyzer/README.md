# League Draft Analyzer (Draft Studio)

The primary senior-project application. It analyzes how drafts relate to gold
trajectories, objective control, comebacks, and wins across 751,339 deduplicated
high-elo ranked matches. The neural Draft Encoder checkpoint is loaded only as an
optional, clearly labelled baseline; everything else is historical evidence.

## Run

From this directory, inside the project virtual environment (see the root
README for setup):

```bash
python app.py                 # http://localhost:8765
python app.py --port 9000     # or PORT=9000 python app.py
streamlit run app.py          # optional local Streamlit wrapper
```

Startup takes about 5 seconds (loading the match table and building pairwise
count matrices). Each draft change is one `POST /api/analyze` that takes about 100 ms.

## Architecture

| File | Responsibility |
|---|---|
| `analysis.py` | Builds `analysis_output/*.parquet` from processed Riot data; archetype rules. |
| `engine.py` | `FastDraftEngine`: comparable-match search, Wilson intervals, objectives, lane matchups, pick and ban scoring, optional neural baseline. **The single source of every statistic.** |
| `server.py` | Standard-library HTTP server: static UI, `GET /api/boot`, `POST /api/analyze`, `GET /healthz`. |
| `static/` | `index.html`, `app.css`, `app.js`: renders draft state and server results. The browser never estimates statistics. |
| `app.py` | Launcher (`python app.py`) and Streamlit wrapper. |

### Pick and ban scoring

A champion is suggested for a role only if it has at least 0.5% of all matches
in that role (≈3,757 games), so rare off-role picks with selection-biased win
rates cannot outrank staples. The score is a weighted mean of win rates, each
shrunk toward 50% with empirical-Bayes pseudo-counts:

| Component | Weight | Prior (games) |
|---|---|---|
| Role win rate | 20% | 1,000 (toward 50%) |
| Ally synergy lift (over individual win rates) | 30% | 200 per pair (toward 0) |
| Enemy counter lift (over individual win rates) | 25% | 200 per pair (toward 0) |
| Direct lane matchup | 25% | 100 (toward the role rate) |

Missing components are dropped and the weights renormalised. Ban threats are
the strongest candidates for the enemy's open roles, at most two per role.
Constants live at the top of `engine.py`. Suggestions use all patches; the patch
selector scopes the historical statistics.

### Comparison modes

- **Auto (recommended)**: starts with exact roles and sides and broadens
  (role-aware, then champion presence, then fewer required picks) until at
  least 250 comparable matches exist. The resolved rule is always shown.
- **Exact roles & sides**: strictest; often sparse for full drafts.
- **Role-aware (either side)**: champions in the selected roles, either team.
- **Champion presence**: champions anywhere in the match.

## Deployment

`server.py` is a single dependency-light process (numpy, pandas, pyarrow; torch
optional). To host it, bind to all interfaces:

```bash
STUDIO_HOST=0.0.0.0 PORT=8080 python server.py
```

Or build and run with the repository `Dockerfile` (after `git lfs pull`):

```bash
docker build -t loldraft-studio .
docker run -p 8080:8080 loldraft-studio
```

The Streamlit wrapper embeds `http://localhost:<port>`, so it only works when
the browser runs on the same machine. It is not suitable for Streamlit
Community Cloud. Deploy `server.py` to a container or VM host instead.

## Build analysis artifacts

```bash
python analysis.py --data-dir ../draft_encoder/data/processed_riot --output-dir analysis_output
```

The analysis deduplicates augmented side-swapped rows by `match_id` before
calculating descriptive statistics. It produces a match-level Parquet table,
champion-role statistics, patch summaries, and `summary.json`.

## Modeling policy

The project does not use synthetic extrapolation for final performance claims.
Synthetic examples may be used for software tests, but all reported research
results come from held-out real matches. The champion-role logistic model is
the current draft-only predictive reference because it outperforms the neural
baseline on the shared held-out data. Any future predictive model must be
regularized, evaluated against that reference, and kept separate from the
historical evidence interface unless it demonstrates reliable improvement.

## Research direction

The central question is:

> How do League draft compositions relate to early economic advantage, objective
> control, and the ability to convert or recover from leads?

Useful follow-up analyses include composition archetype clustering, patch trends,
objective conversion rates conditioned on 10-minute gold, and bootstrap
confidence intervals.
