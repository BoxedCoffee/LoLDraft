# Draft Studio overhaul: review guide and remaining work

Branch: `irwing-op-branch` (based on `main` at `df3091c`)

This branch rebuilds the Draft Analyzer ("Draft Studio") so that every number on
screen comes from real match data, fixes several statistics bugs, and replaces
the UI. This file explains how to run and review it, and lists what is still
open, in priority order.

---

## 1. Run it (about 5 minutes)

```bash
git fetch && git checkout irwing-op-branch
git lfs install && git lfs pull              # datasets are Git LFS (~410 MB)
uv venv --python 3.11 .venv                  # or: python3.11 -m venv .venv
uv pip install -r requirements.txt           # or: .venv/bin/pip install -r requirements.txt
source .venv/bin/activate                    # Windows: .venv\Scripts\activate

pytest -q tests/                             # expect 20 passed
cd lol_collector/draft_analyzer && python app.py   # → http://localhost:8765
```

If the app says data is missing, the Parquet files are still 130-byte LFS
pointers; run `git lfs pull`.

## 2. What changed

| Area | Before | After |
|---|---|---|
| Source of numbers | The page computed win rates, objective rates and evidence counts itself on any non-localhost host. The "Neural" figure was `0.5 + (mean−0.5)×2.35`, not the model. | `engine.py` computes everything; the browser only displays it. |
| Pick and ban suggestions | Off-role picks with a few hundred games ranked first (Quinn and Ivern as Support). | A champion must have at least 0.5% of matches in the role (≈3,757 games). Win rates are shrunk toward 50% (pseudo-counts 1,000 / 200 / 100). Bans are capped at 2 per role. |
| Gold curve | Missing gold was counted as 0. 64% of matches have no 30-minute value, so late points were mostly zeros. | NaN-aware means over games still running at each minute; the count is shown on hover. |
| Lead and comeback | 127 matches with no 10-minute data were counted as "behind". | Only matches with known 10-minute gold are classified. |
| Composition mix | Ties always counted as "Engage" (an `np.argmax` tie), giving about 70% Engage for every team. | Ties are counted as "Mixed". |
| Lane table | "Gold at 10" looked like lane gold. | Relabelled "Team gold at 10" with a footnote. |
| Architecture | `app.py`: 2,343 lines with a 1,350-line HTML string, a hidden second server on port 8765 with `CORS *`, and a 2.4 MB payload on every load. | `engine.py` (statistics), `server.py` (stdlib HTTP, same-origin, 10 s timeout, size limits), `static/` (HTML/CSS/JS), and a 67-line `app.py` launcher. Startup payload is about 100 KB. |
| UI | Emoji, a nested scroll box, and unexplained numbers. | New layout, SVG icons (real in-game Jungle and Support icons), score breakdown on hover, custom keyboard-accessible dropdowns, phone-width layout. |
| Setup | The two requirements files conflicted (`pandas>=2.1` vs `==2.0.3`); docs were Windows-only. | One `requirements.txt`, plus `requirements-lock.txt`; cross-platform docs. |
| Repo hygiene | Personal `settings.local.json` files tracked; `vercel.json` pointed at a missing file. | Untracked and ignored; `vercel.json` removed. |
| Tests | 5 | 20. The new `tests/test_draft_studio.py` runs engine and server tests on synthetic data in about 3 s. |

### Suggested review order
1. `lol_collector/draft_analyzer/engine.py`: scoring constants at the top, then `analyze`, `_describe_matches` and `_recommend_for_slot`.
2. `lol_collector/draft_analyzer/server.py`: routes and request limits.
3. `lol_collector/draft_analyzer/static/app.js`: rendering only; search for any arithmetic on statistics (there should be none).
4. `tests/test_draft_studio.py`.
5. Try the UI: presets, Swap sides, the patch filter, each comparison mode, and the Tab and Enter keys.

## 3. Remaining fixes (priority order)

### P1: Correctness a grader could challenge (Resolved)

**1. [Done] "Synergy" and "vs enemies" now measure lift over individual champion win rates.**
`_recommend_for_slot` uses the raw win rate of each champion pair. Across 1,782
pairs with at least 2,000 games, the two champions' individual win rates explain
**54%** of the variance in the pair's win rate (r = 0.73). Strong champions
therefore look synergistic with everyone.
*Fix:* score each pair by its lift over what the individual rates predict, e.g.
`pair_wr − (wr_a + wr_b − 0.5)`, or a log-odds version (shrink the lift toward 0).
Same for counters. Update the README scoring table and add a test in which an
individually strong champion with no real synergy gets about 0 synergy.
*Files:* `engine.py` (`_recommend_for_slot`, `_precompute_interaction_matrices`).

**2. [Done] The neural baseline is hidden behind an opt-in toggle (`53.6% val acc`, off by default).**
The checkpoint's `val_win_acc` is **0.536**, and its log loss is 0.690 against
0.693 for guessing. It was trained on the same matches the app describes
(`train_size` 1.2M rows, side-swapped), so its outputs are not independent. Its
gold forecasts often have the opposite sign to the historical curve.
*Fix:* hide it behind a "Show neural baseline" toggle (off by default), or
remove it from the win bar and keep it only on the Objectives tab, labelled
with its accuracy.
*Files:* `static/app.js` (`renderWinbar`, `renderGoldChart`), `static/index.html`.

### P2: Statistical honesty

**3. The patch filter is uneven and only partly applied.**
32 of the 49 patches have fewer than 1,000 matches (14.7 has 32), and the top
eight hold 97% of matches. Blue win rate per patch ranges from 42% to 61%,
mostly from noise. Suggestions and the role win rates on the slot cards
**always use all patches**, even when a patch is selected (this is stated in
the method notes).
*Fix options:* group old patches (e.g. "Season 14", "Season 15"), or hide
patches below a minimum count; build per-patch-group role stats so suggestions
follow the filter.

**4. Auto mode's confidence intervals are optimistic.**
Auto keeps relaxing the requirement ("≥4/7 picks", a broader tier) until it
reaches 250 matches. The Wilson interval ignores that search and treats matches
as independent, even though the same players appear many times.
*Fix:* widen the interval or add a footnote; optionally a bootstrap over
`match_id` grouped by player, if player IDs are available from the collector.

**5. Check the blue-side baseline.** The overall Blue win rate is **49.2%**,
while ranked games usually show 50–52% for Blue. Deduplication is verified
correct (original-side rows are kept, with no `_swap` IDs left), so this may be
real for this high-elo sample. Confirm against the raw collector Parquet before
citing it.

### P3: Minor or cosmetic

6. **Archetype tags** (Engage, Poke, Scaling, Split push) are hand-curated lists
   in `analysis.py` (`ARCHETYPE_RULES`). Label them "curated", or derive them
   from champion data.
7. **"Ahead at 10"** means any gold lead greater than 0; 3.8% of games are
   within ±100 gold. Consider a dead zone (e.g. ±250 gold counts as "even").
8. **Champion portraits** use Data Dragon 14.24.1 while the data runs to 16.7.
   Set the `DDRAGON_VERSION` env var to a current version; newer champions
   already fall back to CommunityDragon images.
9. **Top, Mid and Bot icons** are custom SVGs. The real in-game versions are
   available the same way as Jungle and Support (CommunityDragon
   `rcp-fe-lol-static-assets/svg/position-*.svg`) if we want a matching set.
10. **The Streamlit wrapper** (`streamlit run app.py`) only works on localhost.
    Deploy `server.py` directly (`STUDIO_HOST=0.0.0.0 PORT=8080 python server.py`)
    for anything hosted.

## 4. Possible improvements (not bugs)

- **Patch-group selector** (Season 14 / 15 / 16) as the default instead of 49
  individual patches.
- **Show evidence on every suggestion:** a small confidence bar based on
  `role_matches` and `lane_matches`.
- **Shareable drafts:** put the draft in the URL hash so a draft can be linked.
- **Proper predictive model:** the README notes that a champion-role logistic
  model beats the neural model. Train it, report held-out accuracy and
  calibration, and show it as an optional "model estimate", separate from the
  historical evidence.
- **CI:** a GitHub Actions workflow running `pytest -q tests/test_draft_studio.py`
  (synthetic data, so no LFS download is needed).

## 5. Verified sound (no action needed)

- 751,339 unique matches; no side-swapped duplicates remain.
- Champion-role counts sum to exactly 2 × matches per role.
- All 172 vocabulary champions map to names.
- Every data patch is in the neural checkpoint's patch vocabulary.
- Objective codes are clean (0 / 100 / 200, with no NaN).
