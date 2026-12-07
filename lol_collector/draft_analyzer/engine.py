#!/usr/bin/env python3
"""Draft Studio analytics engine.

Single source of truth for every number the Draft Studio UI displays. The
browser never estimates statistics on its own; it renders what this module
returns from the historical match table (and, optionally, the neural baseline).

Data flow:
    analysis_output/*.parquet  (or processed_riot/ via analysis.load_match_table)
        -> FastDraftEngine (int16 draft matrix + pairwise count matrices)
        -> FastDraftEngine.analyze(...)  -> JSON-serialisable dict
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
ENCODER_DIR = APP_DIR.parent / "draft_encoder"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from analysis import (  # noqa: E402
    ARCHETYPE_RULES,
    OBJECTIVES,
    ROLE_LABELS,
    ROLES,
    build_champion_stats,
    champion_archetype_tags,
    load_match_table,
)

DATA_DIR = ENCODER_DIR / "data" / "processed_riot"
OUTPUT_DIR = APP_DIR / "analysis_output"
CHECKPOINT_PATH = ENCODER_DIR / "checkpoints" / "best.pt"

OBJECTIVE_LABELS = {"dragon": "Dragon", "herald": "Herald", "baron": "Baron", "tower": "Tower"}
GOLD_MINUTES = (5, 10, 15, 20, 25, 30)
SIDES = ("blue", "red")

# Data Dragon icon version. Champions released after this version fall back to
# CommunityDragon portraits (see build_champion_metadata). Override with the
# DDRAGON_VERSION environment variable to track newer patches.
DDRAGON_VERSION = os.environ.get("DDRAGON_VERSION", "14.24.1")
POST_DDRAGON_CHAMPS = {"Mel", "Yunara", "Zaahen"}
SPLASH_ID_OVERRIDES = {"Fiddlesticks": "FiddleSticks"}
CDRAGON_BASE = "https://raw.communitydragon.org/latest/plugins"


MODE_AUTO = "Auto (recommended)"
MODE_EXACT = "Exact roles & sides"
MODE_ROLE = "Role-aware (either side)"
MODE_PRESENCE = "Champion presence"
MODES = (MODE_AUTO, MODE_ROLE, MODE_EXACT, MODE_PRESENCE)
ALL_PATCHES = "All patches"

# Minimum comparable matches before Auto mode stops broadening the comparison.
MIN_EVIDENCE = 250
# Patches with fewer matches are still selectable but flagged as low-sample in the UI.
MIN_PATCH_MATCHES = 1000

# ── Recommendation scoring ────────────────────────────────────────────────────
# A champion is only suggested for a role when it is genuinely played there:
# at least MIN_ROLE_PICK_RATE of all matches (and never fewer than
# MIN_ROLE_GAMES_FLOOR games). Without this, off-role picks with a few hundred
# games (selection-biased one-tricks) outrank staple champions.
MIN_ROLE_PICK_RATE = 0.005
MIN_ROLE_GAMES_FLOOR = 500
# Empirical-Bayes pseudo-counts that shrink noisy win rates toward 50%.
ROLE_PRIOR_GAMES = 1000.0
PAIR_PRIOR_GAMES = 200.0
LANE_PRIOR_GAMES = 100.0
# Component weights; each component is a shrunk win rate centred on 50%.
# Components without evidence are dropped and the remaining weights rescaled.
SCORE_WEIGHTS = {"role": 0.20, "syn": 0.30, "cnt": 0.25, "lane": 0.25}
MAX_BANS_PER_ROLE = 2

DEMO_PRESETS: dict[str, dict[str, dict[str, str]]] = {
    "Dive vs. Poke": {
        "blue": {"top": "Ornn", "jng": "Jarvan IV", "mid": "Orianna", "bot": "Kai'Sa", "sup": "Leona"},
        "red": {"top": "Jayce", "jng": "Nidalee", "mid": "Viktor", "bot": "Ezreal", "sup": "Karma"},
    },
    "Scaling vs. Split": {
        "blue": {"top": "K'Sante", "jng": "Sejuani", "mid": "Azir", "bot": "Jinx", "sup": "Lulu"},
        "red": {"top": "Fiora", "jng": "Viego", "mid": "Twisted Fate", "bot": "Caitlyn", "sup": "Lux"},
    },
    "Teamfight vs. Pick": {
        "blue": {"top": "Malphite", "jng": "Amumu", "mid": "Syndra", "bot": "Miss Fortune", "sup": "Rell"},
        "red": {"top": "Camille", "jng": "Lee Sin", "mid": "Ahri", "bot": "Jhin", "sup": "Thresh"},
    },
    "Mid-draft (7/10)": {
        "blue": {"top": "Aatrox", "jng": "Lee Sin", "mid": "Ahri", "bot": "Jinx", "sup": ""},
        "red": {"top": "Renekton", "jng": "Vi", "mid": "", "bot": "Caitlyn", "sup": ""},
    },
}

def _load_draft_model_class() -> Any:
    """Import DraftModel from draft_encoder/model.py without touching sys.path.

    draft_encoder/ and draft_analyzer/ both contain an ``app.py``; putting both
    directories on sys.path would make ``import app`` ambiguous.
    """
    spec = importlib.util.spec_from_file_location("draft_encoder_model", ENCODER_DIR / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DraftModel


try:  # The neural baseline is optional; the analyzer works without torch.
    import torch

    DraftModel = _load_draft_model_class()
    HAS_TORCH = True
except (ImportError, FileNotFoundError, AttributeError):  # pragma: no cover - depends on the environment
    torch = None
    DraftModel = None
    HAS_TORCH = False


def _ddragon_slug(name: str) -> str:
    return name.replace(" ", "").replace("'", "").replace(".", "").replace("&", "")


def build_champion_metadata(encoder_data_dir: Path) -> tuple[dict[str, str], dict[str, dict]]:
    """Map dataset vocabulary IDs to champion names and build portrait URLs."""
    id_to_name: dict[str, str] = {}
    riot_id_to_name: dict[str, str] = {}
    champ_meta: dict[str, dict] = {}

    full_mapping_path = encoder_data_dir / "full_champion_mapping.json"
    if full_mapping_path.exists():
        full_mapping = json.loads(full_mapping_path.read_text(encoding="utf-8"))
        riot_id_to_name.update({str(riot_id): name for name, riot_id in full_mapping.items()})

    champion_data_path = encoder_data_dir / "champion_data.json"
    if champion_data_path.exists():
        champion_data = json.loads(champion_data_path.read_text(encoding="utf-8"))
        for key, entry in champion_data.items():
            name = entry.get("name")
            if not name:
                continue
            riot_id = entry.get("riot_id") or key
            ddragon_id = entry.get("ddragon_id") or _ddragon_slug(name)
            champ_meta[name] = _champion_entry(name, entry.get("title", ""), riot_id, ddragon_id)
            id_to_name[str(key)] = name
            if entry.get("riot_id") is not None:
                riot_id_to_name[str(entry["riot_id"])] = name

    vocab_path = encoder_data_dir / "processed_riot" / "champion_vocab.json"
    if vocab_path.exists():
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        for riot_id, vocab_id in vocab.items():
            if riot_id != "<UNK>" and str(riot_id) in riot_id_to_name:
                id_to_name[str(vocab_id)] = riot_id_to_name[str(riot_id)]

    for riot_id, name in riot_id_to_name.items():
        id_to_name.setdefault(riot_id, name)

    return id_to_name, champ_meta


def _champion_entry(name: str, title: str, riot_id: Any, ddragon_id: str) -> dict[str, Any]:
    rid = int(riot_id) if str(riot_id).isdigit() else -1
    cdrag_icon = f"{CDRAGON_BASE}/rcp-be-lol-game-data/global/default/v1/champion-icons/{rid}.png"
    if name in POST_DDRAGON_CHAMPS:
        image = cdrag_icon
        splash = (
            f"{CDRAGON_BASE}/rcp-be-lol-game-data/global/default/assets/characters/"
            f"{ddragon_id.lower()}/skins/base/images/{ddragon_id.lower()}_splash_tile_0.jpg"
        )
    else:
        image = f"https://ddragon.leagueoflegends.com/cdn/{DDRAGON_VERSION}/img/champion/{ddragon_id}.png"
        splash_id = SPLASH_ID_OVERRIDES.get(name, ddragon_id)
        splash = f"https://ddragon.leagueoflegends.com/cdn/img/champion/splash/{splash_id}_0.jpg"
    arch_str = champion_archetype_tags(name)
    return {
        "name": name,
        "title": title,
        "image": image,
        "fallback_image": cdrag_icon,
        "splash": splash,
        "archetypes": [t.strip() for t in arch_str.split(",") if t.strip()],
    }


def wilson_ci(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    center = (wins + z * z / 2.0) / (n + z * z)
    margin = z * math.sqrt(max(0.0, wins * (n - wins) / n + z * z / 4.0)) / (n + z * z)
    return float(center - margin), float(center + margin)


def _shrink(wins: float, games: float, prior_games: float, prior_rate: float = 0.5) -> float:
    return (wins + prior_games * prior_rate) / (games + prior_games)


def _r4(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4)


class FastDraftEngine:
    """In-memory draft analytics over every match in the processed dataset."""

    def __init__(self) -> None:
        cache_npz = OUTPUT_DIR / "engine_cache.npz"
        cache_meta = OUTPUT_DIR / "engine_meta.json"
        if cache_npz.exists() and cache_meta.exists():
            self._load_from_cache(cache_npz, cache_meta)
            self._neural_lock = threading.Lock()
            self.predictor = self._load_neural_model()
            return

        match_parquet = OUTPUT_DIR / "match_analysis.parquet"
        stats_parquet = OUTPUT_DIR / "champion_role_stats.parquet"
        if match_parquet.exists() and stats_parquet.exists():
            table = pd.read_parquet(match_parquet)
            stats = pd.read_parquet(stats_parquet)
        else:
            table = load_match_table(DATA_DIR)
            stats = build_champion_stats(table)

        self.id_to_name, self.champ_meta = build_champion_metadata(ENCODER_DIR / "data")
        to_name = lambda v: self.id_to_name.get(str(v), str(v))  # noqa: E731
        for role in ROLES:
            for side in SIDES:
                col = f"{side}_{role}"
                table[col] = table[col].map(to_name)
        stats = stats.copy()
        stats["champion"] = stats["champion"].map(to_name)

        self.total_matches = len(table)
        all_names = sorted(
            set(self.champ_meta) | set(stats["champion"].dropna().astype(str).unique()),
            key=str.casefold,
        )
        for name in all_names:
            if name not in self.champ_meta:
                self.champ_meta[name] = _champion_entry(name, "", -1, _ddragon_slug(name))

        self.all_champions = all_names
        self.name_to_idx: dict[str, int] = {name: i + 1 for i, name in enumerate(all_names)}

        n_rows = len(table)
        self.draft_mat = np.zeros((n_rows, 10), dtype=np.int16)
        for r_idx, role in enumerate(ROLES):
            self.draft_mat[:, r_idx] = table[f"blue_{role}"].map(self.name_to_idx).fillna(0).to_numpy(dtype=np.int16)
            self.draft_mat[:, r_idx + 5] = table[f"red_{role}"].map(self.name_to_idx).fillna(0).to_numpy(dtype=np.int16)

        self.patches = table["patch"].fillna("").astype(str).to_numpy()
        self.unique_patches = sorted(
            (p for p in pd.unique(self.patches) if p),
            key=lambda p: tuple(int(x) if x.isdigit() else 0 for x in p.split(".")),
            reverse=True,
        )
        self.blue_win = table["blue_win"].to_numpy(dtype=np.bool_)
        # Gold differences stay NaN when unknown (games that ended earlier, or
        # missing timelines). Filling with 0 would drag means toward "even".
        self.gold = {
            m: (table[f"gold_diff_{m}"].to_numpy(dtype=np.float32, na_value=np.nan)
                if f"gold_diff_{m}" in table else np.full(n_rows, np.nan, dtype=np.float32))
            for m in GOLD_MINUTES
        }
        # Lead state at 10 minutes is only defined where gold@10 is known.
        self.gold10_known = ~np.isnan(self.gold[10])
        self.blue_ahead_10 = self.gold10_known & (np.nan_to_num(self.gold[10]) > 0)
        self.obj_team = {
            o: (table[f"first_{o}_team"].fillna(0).to_numpy(dtype=np.int16)
                if f"first_{o}_team" in table else np.zeros(n_rows, dtype=np.int16))
            for o in OBJECTIVES
        }

        self.arch_labels = list(ARCHETYPE_RULES)
        self.champ_arch_mask = np.zeros((len(all_names) + 1, len(self.arch_labels)), dtype=np.int8)
        for c_name, c_idx in self.name_to_idx.items():
            for a_idx, a_label in enumerate(self.arch_labels):
                if c_name.casefold() in ARCHETYPE_RULES[a_label]:
                    self.champ_arch_mask[c_idx, a_idx] = 1

        self.min_role_games = max(MIN_ROLE_GAMES_FLOOR, int(round(MIN_ROLE_PICK_RATE * self.total_matches)))
        self.role_stats_map: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLES}
        for row in stats.itertuples(index=False):
            r, c = str(row.role), str(row.champion)
            if r in self.role_stats_map and c in self.name_to_idx:
                self.role_stats_map[r].append({
                    "champion": c,
                    "cid": self.name_to_idx[c],
                    "matches": int(row.matches),
                    "win_rate": round(float(row.win_rate), 4),
                    "mean_gold_diff_10": round(float(row.mean_gold_diff_10), 1),
                    "eligible": int(row.matches) >= self.min_role_games,
                })
        for entries in self.role_stats_map.values():
            entries.sort(key=lambda e: e["matches"], reverse=True)

        self._precompute_interaction_matrices()
        self._neural_lock = threading.Lock()
        self.predictor = self._load_neural_model()

    # ── Precomputation ────────────────────────────────────────────────────────
    def _load_from_cache(self, cache_npz: Path, cache_meta: Path) -> None:
        import json
        self.id_to_name, self.champ_meta = build_champion_metadata(ENCODER_DIR / "data")
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        self.total_matches = int(meta["total_matches"])
        self.all_champions = list(meta["all_champions"])
        for name in self.all_champions:
            if name not in self.champ_meta:
                self.champ_meta[name] = _champion_entry(name, "", -1, _ddragon_slug(name))
        self.name_to_idx = {name: i + 1 for i, name in enumerate(self.all_champions)}
        self.unique_patches = list(meta["unique_patches"])
        self.min_role_games = int(meta["min_role_games"])
        self.role_stats_map = meta["role_stats_map"]
        self.global_blue_wr = float(meta["global_blue_wr"])
        self.arch_labels = list(ARCHETYPE_RULES)

        with np.load(cache_npz) as data:
            self.draft_mat = data["draft_mat"]
            self.patches = data["patches"]
            self.blue_win = data["blue_win"]
            self.gold10_known = data["gold10_known"]
            self.blue_ahead_10 = data["blue_ahead_10"]
            self.champ_arch_mask = data["champ_arch_mask"]
            self.lane_games = data["lane_games"]
            self.lane_wins = data["lane_wins"]
            self.lane_gold = data["lane_gold"]
            self.lane_gold_n = data["lane_gold_n"]
            self.syn_games = data["syn_games"]
            self.syn_wins = data["syn_wins"]
            self.cnt_games = data["cnt_games"]
            self.cnt_wins = data["cnt_wins"]
            self.champ_wr = data["champ_wr"]
            self.gold = {m: data[f"gold_{m}"] for m in GOLD_MINUTES}
            self.obj_team = {o: data[f"obj_{o}"] for o in OBJECTIVES}

    def _precompute_interaction_matrices(self) -> None:
        """Pairwise game/win counts for same-team synergy, cross-team counters and lanes.

        All counts are from Blue's perspective in the raw table and symmetrised so
        that ``*_wins[a, b]`` is the number of games champion ``a`` won while
        paired with (or against) champion ``b``.
        """
        C = len(self.all_champions) + 1
        bw = self.blue_win.astype(np.float64)
        rw = 1.0 - bw
        g10_known = self.gold10_known.astype(np.float64)
        g10 = np.nan_to_num(self.gold[10].astype(np.float64))
        dm = self.draft_mat.astype(np.int32)

        self.global_blue_wr = float(bw.mean()) if len(bw) else 0.5

        def pair_counts(a: np.ndarray, b: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
            return np.bincount(a * C + b, weights=weights, minlength=C * C).reshape(C, C)

        self.lane_games = np.zeros((5, C, C), dtype=np.int32)
        self.lane_wins = np.zeros((5, C, C), dtype=np.float64)
        self.lane_gold = np.zeros((5, C, C), dtype=np.float64)
        self.lane_gold_n = np.zeros((5, C, C), dtype=np.float64)  # games with known gold@10
        for r in range(5):
            bc, rc = dm[:, r], dm[:, r + 5]
            g = pair_counts(bc, rc)
            w = pair_counts(bc, rc, bw)
            gold = pair_counts(bc, rc, g10)
            gold_n = pair_counts(bc, rc, g10_known)
            self.lane_games[r] = g + g.T
            self.lane_wins[r] = w + (g.T - w.T)
            self.lane_gold[r] = gold - gold.T
            self.lane_gold_n[r] = gold_n + gold_n.T

        self.syn_games = np.zeros((C, C), dtype=np.int32)
        self.syn_wins = np.zeros((C, C), dtype=np.float64)
        for i in range(5):
            for j in range(i + 1, 5):
                gb, wb = pair_counts(dm[:, i], dm[:, j]), pair_counts(dm[:, i], dm[:, j], bw)
                gr, wr = pair_counts(dm[:, i + 5], dm[:, j + 5]), pair_counts(dm[:, i + 5], dm[:, j + 5], rw)
                self.syn_games += gb + gb.T + gr + gr.T
                self.syn_wins += wb + wb.T + wr + wr.T

        self.cnt_games = np.zeros((C, C), dtype=np.int32)
        self.cnt_wins = np.zeros((C, C), dtype=np.float64)
        for i in range(5):
            for j in range(5):
                g = pair_counts(dm[:, i], dm[:, j + 5])
                w = pair_counts(dm[:, i], dm[:, j + 5], bw)
                self.cnt_games += g + g.T
                self.cnt_wins += w + (g.T - w.T)

        # Per-champion overall shrunk win rates used as the independence baseline
        # for synergy and counter lift (so individually strong champions do not
        # appear synergistic with everyone).
        champ_games = np.zeros(C, dtype=np.float64)
        champ_wins = np.zeros(C, dtype=np.float64)
        for i in range(5):
            champ_games += np.bincount(dm[:, i], minlength=C)
            champ_wins += np.bincount(dm[:, i], weights=bw, minlength=C)
            champ_games += np.bincount(dm[:, i + 5], minlength=C)
            champ_wins += np.bincount(dm[:, i + 5], weights=rw, minlength=C)
        self.champ_wr = (champ_wins + ROLE_PRIOR_GAMES * 0.5) / (champ_games + ROLE_PRIOR_GAMES)

    def _load_neural_model(self) -> dict[str, Any] | None:
        if not HAS_TORCH or not CHECKPOINT_PATH.exists():
            return None
        try:
            ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
            champion_vocab = ckpt["champion_vocab"]
            patch_vocab = ckpt.get("patch_vocab") or {}
            cfg = ckpt.get("config", {})
            model_cfg = cfg.get("model", {})
            model = DraftModel(
                num_champions=len(champion_vocab),
                champion_dim=model_cfg.get("champion_dim", 64),
                draft_dim=model_cfg.get("draft_dim", 256),
                num_patches=len(patch_vocab),
                patch_dim=model_cfg.get("patch_dim", 16),
                team_hidden=model_cfg.get("team_hidden", 512),
                num_team_layers=model_cfg.get("num_team_layers", 3),
                num_gold_points=6,
                num_objectives=4,
                dropout=0.0,
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            name_to_vocab_id: dict[str, int] = {}
            full_map_path = ENCODER_DIR / "data" / "full_champion_mapping.json"
            if full_map_path.exists():
                for name, riot_id in json.loads(full_map_path.read_text(encoding="utf-8")).items():
                    if str(riot_id) in champion_vocab:
                        name_to_vocab_id[name] = int(champion_vocab[str(riot_id)])
            return {
                "model": model,
                "patch_vocab": patch_vocab,
                "name_to_vocab_id": name_to_vocab_id,
                "gold_scale": float(cfg.get("training", {}).get("gold_scale", 5000.0)),
            }
        except Exception as exc:  # pragma: no cover - depends on checkpoint
            print(f"[engine] neural baseline unavailable: {exc}", file=sys.stderr)
            return None

    # ── Input handling ────────────────────────────────────────────────────────
    def sanitize_draft(self, blue: Any, red: Any) -> tuple[dict[str, str], dict[str, str]]:
        """Keep only known roles and champions; drop champions already used elsewhere."""
        used: set[str] = set()
        out: list[dict[str, str]] = []
        for team in (blue, red):
            clean = {r: "" for r in ROLES}
            if isinstance(team, dict):
                for r in ROLES:
                    name = team.get(r)
                    if isinstance(name, str) and name in self.name_to_idx and name not in used:
                        clean[r] = name
                        used.add(name)
            out.append(clean)
        return out[0], out[1]

    # ── Neural baseline ───────────────────────────────────────────────────────
    def run_neural(self, blue: dict[str, str], red: dict[str, str], patch: str) -> dict[str, Any] | None:
        if self.predictor is None:
            return None
        name_to_id = self.predictor["name_to_vocab_id"]
        blue_ids = [name_to_id.get(blue.get(r, ""), 0) for r in ROLES]
        red_ids = [name_to_id.get(red.get(r, ""), 0) for r in ROLES]
        if not any(blue_ids) and not any(red_ids):
            return None
        patch_vocab = self.predictor["patch_vocab"]
        patch_id = patch_vocab.get(str(patch), patch_vocab.get("<UNK>", 0))
        with self._neural_lock, torch.inference_mode():
            _, win_logit, gold_pred, obj_logits = self.predictor["model"](
                torch.tensor([blue_ids], dtype=torch.long),
                torch.tensor([red_ids], dtype=torch.long),
                torch.tensor([patch_id], dtype=torch.long),
            )
            win_prob = float(torch.sigmoid(win_logit).item())
            gold_curve = [round(float(x * self.predictor["gold_scale"]), 1) for x in gold_pred[0].cpu().numpy()]
            obj_probs = {}
            for name, logits in zip(OBJECTIVES, obj_logits):
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                obj_probs[name] = {"none": _r4(probs[0]), "blue": _r4(probs[1]), "red": _r4(probs[2])}
        return {"blue_win_prob": _r4(win_prob), "gold_curve": gold_curve, "obj_probs": obj_probs}

    # ── Historical analysis ───────────────────────────────────────────────────
    def analyze(
        self,
        blue: Any,
        red: Any,
        active_side: str = "blue",
        active_role: str = "sup",
        mode: str = MODE_AUTO,
        patch: str = ALL_PATCHES,
        min_evidence: int = MIN_EVIDENCE,
    ) -> dict[str, Any]:
        """Describe historical matches comparable to the (partial) draft."""
        blue, red = self.sanitize_draft(blue, red)
        active_side = active_side if active_side in SIDES else "blue"
        active_role = active_role if active_role in ROLES else "sup"
        mode = mode if mode in MODES else MODE_AUTO
        patch = patch if patch in self.unique_patches else ALL_PATCHES

        if patch != ALL_PATCHES:
            scoped_indices = np.flatnonzero(self.patches == patch)
        else:
            scoped_indices = np.arange(self.total_matches)
        n_scoped = len(scoped_indices)
        sub_mat = self.draft_mat[scoped_indices]

        selected: list[tuple[int, int, int]] = []  # (column, role index, champion id)
        for r_idx, r in enumerate(ROLES):
            if blue[r]:
                selected.append((r_idx, r_idx, self.name_to_idx[blue[r]]))
            if red[r]:
                selected.append((r_idx + 5, r_idx, self.name_to_idx[red[r]]))
        n_sel = len(selected)

        if n_sel == 0:
            sim_local_idx = np.arange(n_scoped)
            resolved_mode = "All matches"
            ladder = [{"mode": m, "matches": n_scoped} for m in (MODE_EXACT, MODE_ROLE, MODE_PRESENCE)]
        else:
            exact_hits = np.zeros(n_scoped, dtype=np.int8)
            role_hits = np.zeros(n_scoped, dtype=np.int8)
            pres_hits = np.zeros(n_scoped, dtype=np.int8)
            for col_idx, role_idx, cid in selected:
                exact_hits += sub_mat[:, col_idx] == cid
                role_hits += (sub_mat[:, role_idx] == cid) | (sub_mat[:, role_idx + 5] == cid)
                pres_hits += (sub_mat == cid).any(axis=1)
            tiers = ((MODE_EXACT, exact_hits), (MODE_ROLE, role_hits), (MODE_PRESENCE, pres_hits))
            ladder = [{"mode": m, "matches": int(np.sum(v == n_sel))} for m, v in tiers]

            if mode != MODE_AUTO:
                vec = dict(tiers)[mode]
                sim_local_idx = np.flatnonzero(vec == n_sel)
                resolved_mode = f"{mode} · all {n_sel} picks"
            else:
                sim_local_idx, resolved_mode = None, ""
                for req in range(n_sel, 0, -1):
                    for m_name, vec in tiers:
                        hits = np.flatnonzero(vec >= req)
                        if len(hits) >= min_evidence:
                            sim_local_idx = hits
                            resolved_mode = f"{m_name} · ≥{req}/{n_sel} picks"
                            break
                    if sim_local_idx is not None:
                        break
                if sim_local_idx is None:
                    sim_local_idx = np.flatnonzero(pres_hits >= 1)
                    resolved_mode = f"{MODE_PRESENCE} · ≥1/{n_sel} picks"

        sim_idx = scoped_indices[sim_local_idx]
        n_sim = len(sim_idx)
        baseline_wr = float(self.blue_win[scoped_indices].mean()) if n_scoped else 0.5

        result: dict[str, Any] = {
            "draft": {"blue": blue, "red": red},
            "active": {"side": active_side, "role": active_role},
            "patch": patch,
            "mode": mode,
            "scoped_matches": n_scoped,
            "similar_matches": n_sim,
            "resolved_mode": resolved_mode,
            "baseline_wr": _r4(baseline_wr),
            "ladder": ladder,
            "low_evidence": n_sim < min_evidence,
        }
        result.update(self._describe_matches(sim_idx))
        obs = result["observed_blue_wr"]
        result["wr_delta_pts"] = round((obs - baseline_wr) * 100, 1) if obs is not None else None
        result["lane_matchups"] = self._lane_matchups(blue, red)
        # Every eligible candidate is returned so the UI can sort its grid by fit.
        result["recommendations"] = self._recommend_for_slot(blue, red, active_side, active_role, top_k=None)
        result["bans"] = self._recommend_bans(blue, red, active_side, top_k=6)
        result["neural"] = self.run_neural(blue, red, patch)
        return result

    def _describe_matches(self, idx: np.ndarray) -> dict[str, Any]:
        n = len(idx)
        if n == 0:
            return {
                "observed_blue_wr": None, "observed_red_wr": None, "ci_low": None, "ci_high": None,
                "lead_conversion_10": None, "lead_conversion_n": 0,
                "comeback_rate_10": None, "comeback_n": 0,
                "gold_curve_hist": None, "gold_curve_n": [0] * len(GOLD_MINUTES),
                "objectives": {}, "arch_dist": {"blue": {}, "red": {}},
            }
        wins = self.blue_win[idx]
        ci_low, ci_high = wilson_ci(float(wins.sum()), n)
        ahead = self.blue_ahead_10[idx]
        behind = self.gold10_known[idx] & ~ahead
        gold_curve, gold_n = [], []
        for m in GOLD_MINUTES:
            vals = self.gold[m][idx]
            known = int(np.count_nonzero(~np.isnan(vals)))
            gold_curve.append(round(float(np.nanmean(vals)), 1) if known else None)
            gold_n.append(known)

        objectives = {}
        for obj in OBJECTIVES:
            team = self.obj_team[obj][idx]
            b_first, r_first = team == 100, team == 200
            n_taken = int(b_first.sum() + r_first.sum())
            objectives[obj] = {
                "label": OBJECTIVE_LABELS[obj],
                "observed": n_taken,
                "none_rate": _r4(1.0 - n_taken / n),
                "blue_first": _r4(b_first.sum() / n_taken) if n_taken else None,
                "red_first": _r4(r_first.sum() / n_taken) if n_taken else None,
                "blue_win_if_first": _r4(wins[b_first].mean()) if b_first.any() else None,
                "red_win_if_first": _r4(1.0 - wins[r_first].mean()) if r_first.any() else None,
                "blue_win_ahead_first": _r4(wins[b_first & ahead].mean()) if (b_first & ahead).any() else None,
                "blue_win_behind_first": _r4(wins[b_first & behind].mean()) if (b_first & behind).any() else None,
            }

        # Evenly spaced sample so the archetype mix is not biased toward the
        # first patches stored in the table.
        sample = idx if n <= 5000 else idx[np.linspace(0, n - 1, 5000).astype(np.int64)]
        arch_dist = {}
        for start, side in ((0, "blue"), (5, "red")):
            tag_sums = self.champ_arch_mask[self.draft_mat[sample, start:start + 5]].sum(axis=1)
            max_tags = np.max(tag_sums, axis=1)
            # A team has a single identity only when one archetype strictly leads;
            # ties are "Mixed" (np.argmax alone would always favour the first label).
            n_leaders = np.sum(tag_sums == max_tags[:, None], axis=1)
            top_a = np.argmax(tag_sums, axis=1)
            unique = (max_tags >= 1) & (n_leaders == 1)
            counts = {}
            for a_i, a_label in enumerate(self.arch_labels):
                c = int(np.sum(unique & (top_a == a_i)))
                if c:
                    counts[a_label] = round(c / len(sample) * 100, 1)
            for label, mask in (("Mixed", (max_tags >= 1) & (n_leaders > 1)), ("Balanced", max_tags == 0)):
                c = int(np.sum(mask))
                if c:
                    counts[label] = round(c / len(sample) * 100, 1)
            arch_dist[side] = counts

        blue_wr = float(wins.mean())
        return {
            "observed_blue_wr": _r4(blue_wr),
            "observed_red_wr": _r4(1.0 - blue_wr),
            "ci_low": _r4(ci_low),
            "ci_high": _r4(ci_high),
            "lead_conversion_10": _r4(wins[ahead].mean()) if ahead.any() else None,
            "lead_conversion_n": int(ahead.sum()),
            "comeback_rate_10": _r4(wins[behind].mean()) if behind.any() else None,
            "comeback_n": int(behind.sum()),
            "gold_curve_hist": gold_curve,
            "gold_curve_n": gold_n,
            "objectives": objectives,
            "arch_dist": arch_dist,
        }

    def _lane_matchups(self, blue: dict[str, str], red: dict[str, str]) -> list[dict[str, Any]]:
        rows = []
        for r_idx, r in enumerate(ROLES):
            if not (blue[r] and red[r]):
                continue
            b_cid, r_cid = self.name_to_idx[blue[r]], self.name_to_idx[red[r]]
            n = int(self.lane_games[r_idx, b_cid, r_cid])
            rows.append({
                "role": r,
                "blue_champ": blue[r],
                "red_champ": red[r],
                "matches": n,
                "blue_wr": _r4(self.lane_wins[r_idx, b_cid, r_cid] / n) if n else None,
                "gold_10": self._lane_gold_10(r_idx, b_cid, r_cid),
            })
        return rows

    def _lane_gold_10(self, r_idx: int, a: int, b: int) -> float | None:
        n = self.lane_gold_n[r_idx, a, b]
        return round(float(self.lane_gold[r_idx, a, b] / n), 1) if n else None

    # ── Recommendations ───────────────────────────────────────────────────────
    def _recommend_for_slot(
        self,
        blue: dict[str, str],
        red: dict[str, str],
        side: str,
        role: str,
        top_k: int | None = 10,
    ) -> list[dict[str, Any]]:
        """Rank champions genuinely played in ``role`` for ``side``'s open slot.

        score = weighted mean of four shrunk win rates (role, ally synergy,
        enemy counter, direct lane). Components without evidence are dropped
        and the remaining weights renormalised.
        """
        r_idx = ROLES.index(role)
        own, opp = (blue, red) if side == "blue" else (red, blue)
        ally_cids = [self.name_to_idx[c] for r, c in own.items() if r != role and c]
        enemy_cids = [self.name_to_idx[c] for c in opp.values() if c]
        opp_laner = opp.get(role, "")
        opp_cid = self.name_to_idx.get(opp_laner, 0)
        taken = {c for c in (*blue.values(), *red.values()) if c}

        candidates = []
        for entry in self.role_stats_map.get(role, []):
            champ = entry["champion"]
            if champ in taken or not entry["eligible"]:
                continue
            cid, n_role = entry["cid"], entry["matches"]
            role_wr = _shrink(entry["win_rate"] * n_role, n_role, ROLE_PRIOR_GAMES)

            comps: dict[str, float] = {"role": role_wr}
            syn_lift = cnt_lift = syn_wr = cnt_wr = lane_wr_raw = None
            wr_c = float(self.champ_wr[cid])
            if ally_cids:
                lifts = []
                for a in ally_cids:
                    n_pair = float(self.syn_games[cid, a])
                    expected = min(0.95, max(0.05, wr_c + float(self.champ_wr[a]) - 0.5))
                    raw_lift = (float(self.syn_wins[cid, a]) / n_pair - expected) if n_pair > 0 else 0.0
                    lifts.append(raw_lift * (n_pair / (n_pair + PAIR_PRIOR_GAMES)))
                syn_lift = float(np.mean(lifts))
                syn_wr = 0.5 + syn_lift
                comps["syn"] = syn_wr
            if enemy_cids:
                lifts = []
                for e in enemy_cids:
                    n_pair = float(self.cnt_games[cid, e])
                    expected = min(0.95, max(0.05, 0.5 + wr_c - float(self.champ_wr[e])))
                    raw_lift = (float(self.cnt_wins[cid, e]) / n_pair - expected) if n_pair > 0 else 0.0
                    lifts.append(raw_lift * (n_pair / (n_pair + PAIR_PRIOR_GAMES)))
                cnt_lift = float(np.mean(lifts))
                cnt_wr = 0.5 + cnt_lift
                comps["cnt"] = cnt_wr
            lane_n = int(self.lane_games[r_idx, cid, opp_cid]) if opp_cid else 0
            lane_gold = entry["mean_gold_diff_10"]
            if lane_n:
                lane_wins = float(self.lane_wins[r_idx, cid, opp_cid])
                lane_wr_raw = lane_wins / lane_n
                comps["lane"] = _shrink(lane_wins, lane_n, LANE_PRIOR_GAMES, role_wr)
                lane_gold_known = self._lane_gold_10(r_idx, cid, opp_cid)
                if lane_gold_known is not None:
                    lane_gold = lane_gold_known

            # Components without evidence are absent; renormalise the rest.
            score = sum(SCORE_WEIGHTS[k] * v for k, v in comps.items()) / sum(SCORE_WEIGHTS[k] for k in comps)

            candidates.append({
                "champion": champ,
                "role": role,
                "score": round(score * 100, 1),
                "role_wr": round(entry["win_rate"] * 100, 1),
                "role_matches": n_role,
                "syn_lift": round(syn_lift * 100, 1) if syn_lift is not None else None,
                "cnt_lift": round(cnt_lift * 100, 1) if cnt_lift is not None else None,
                "syn_wr": round(syn_wr * 100, 1) if syn_wr is not None else None,
                "cnt_wr": round(cnt_wr * 100, 1) if cnt_wr is not None else None,
                "lane_wr": round(lane_wr_raw * 100, 1) if lane_wr_raw is not None else None,
                "lane_matches": lane_n,
                "opp_laner": opp_laner or None,
                "gold_10": round(lane_gold, 1),
            })

        candidates.sort(key=lambda x: (x["score"], x["role_matches"]), reverse=True)
        return candidates[:top_k]

    def _recommend_bans(self, blue: dict[str, str], red: dict[str, str], side: str, top_k: int = 6) -> list[dict[str, Any]]:
        """Strongest picks available to the enemy's still-open roles.

        At most ``MAX_BANS_PER_ROLE`` threats per role (unless only one role is
        open) so a single role cannot crowd out the others.
        """
        enemy_side = "red" if side == "blue" else "blue"
        enemy = red if side == "blue" else blue
        open_roles = [r for r in ROLES if not enemy[r]]
        per_role_cap = top_k if len(open_roles) <= 1 else MAX_BANS_PER_ROLE
        pool = []
        for role in open_roles:
            pool.extend(self._recommend_for_slot(blue, red, enemy_side, role, top_k=5))
        pool.sort(key=lambda x: (x["score"], x["role_matches"]), reverse=True)
        seen: set[str] = set()
        per_role: dict[str, int] = {}
        out = []
        for item in pool:
            if item["champion"] in seen or per_role.get(item["role"], 0) >= per_role_cap:
                continue
            seen.add(item["champion"])
            per_role[item["role"]] = per_role.get(item["role"], 0) + 1
            out.append(item)
            if len(out) >= top_k:
                break
        return out

    # ── Boot payload for the browser ──────────────────────────────────────────
    def boot_payload(self) -> dict[str, Any]:
        """Static metadata the UI needs once at load (no statistics are estimated client-side)."""
        return {
            "totalMatches": self.total_matches,
            "patches": self.unique_patches,
            "patchCounts": {p: int(n) for p, n in zip(*np.unique(self.patches, return_counts=True)) if p},
            "allPatches": ALL_PATCHES,
            "modes": list(MODES),
            "minEvidence": MIN_EVIDENCE,
            "minPatchMatches": MIN_PATCH_MATCHES,
            "minRoleGames": self.min_role_games,
            "roles": ROLES,
            "roleLabels": ROLE_LABELS,
            "presets": DEMO_PRESETS,
            "champions": self.all_champions,
            "champMeta": self.champ_meta,
            "rolePools": {
                r: [[e["champion"], e["matches"], e["win_rate"], e["eligible"]] for e in entries]
                for r, entries in self.role_stats_map.items()
            },
            "hasNeural": self.predictor is not None,
            "scoring": {
                "weights": SCORE_WEIGHTS,
                "rolePriorGames": ROLE_PRIOR_GAMES,
                "pairPriorGames": PAIR_PRIOR_GAMES,
                "lanePriorGames": LANE_PRIOR_GAMES,
            },
        }
