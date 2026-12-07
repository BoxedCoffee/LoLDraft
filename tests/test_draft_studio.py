"""Tests for the Draft Studio engine (engine.py) and HTTP server (server.py).

Uses a small synthetic match table so the suite does not depend on the large
Git LFS datasets and runs in a few seconds.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYZER_DIR = Path(__file__).resolve().parents[1] / "lol_collector" / "draft_analyzer"
sys.path.insert(0, str(ANALYZER_DIR))

import engine as engine_mod  # noqa: E402
import server as server_mod  # noqa: E402

ROLES = engine_mod.ROLES
POOLS = {
    "top": ["Aatrox", "Renekton", "Ornn", "Fiora"],
    "jng": ["Lee Sin", "Vi", "Sejuani", "Amumu"],
    "mid": ["Ahri", "Zoe", "Syndra", "Orianna"],
    "bot": ["Jinx", "Caitlyn", "Ezreal", "Jhin"],
    "sup": ["Thresh", "Nami", "Leona", "Lulu"],
}
N_MATCHES = 4000
RARE_PICK = "Quinn"  # off-role support with a tiny, perfect record
RARE_GAMES = 30
NO_GOLD10 = range(30, 40)  # matches with no timeline at 10 minutes


def _synthetic_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(N_MATCHES):
        row = {"match_id": f"M{i}", "patch": "16.1" if i % 2 else "16.2"}
        for role, pool in POOLS.items():
            blue, red = rng.choice(pool, size=2, replace=False)
            row[f"blue_{role}"], row[f"red_{role}"] = blue, red
        if i < RARE_GAMES:
            row["blue_sup"] = RARE_PICK
        row["blue_win"] = bool(i < RARE_GAMES or rng.random() < 0.5)
        for m in engine_mod.GOLD_MINUTES:
            row[f"gold_diff_{m}"] = float(rng.normal(0, 800))
        if i % 5 == 0:  # games that ended before 30 minutes
            row["gold_diff_30"] = float("nan")
        if i in NO_GOLD10:
            row["gold_diff_10"] = float("nan")
        row["blue_ahead_10"] = row["gold_diff_10"] > 0  # NaN > 0 is False, as in analysis.py
        for obj in engine_mod.OBJECTIVES:
            row[f"first_{obj}_team"] = int(rng.choice([0, 100, 200]))
        rows.append(row)
    table = pd.DataFrame(rows)

    stats_rows = []
    for role in ROLES:
        long = pd.concat([
            pd.DataFrame({"champion": table[f"blue_{role}"], "win": table["blue_win"], "g10": table["gold_diff_10"]}),
            pd.DataFrame({"champion": table[f"red_{role}"], "win": ~table["blue_win"], "g10": -table["gold_diff_10"]}),
        ])
        for champ, grp in long.groupby("champion"):
            stats_rows.append({
                "champion": champ, "role": role, "matches": len(grp),
                "win_rate": grp["win"].mean(), "mean_gold_diff_10": grp["g10"].mean(),
            })
    return table, pd.DataFrame(stats_rows)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("analysis_output")
    table, stats = _synthetic_tables()
    table.to_parquet(out_dir / "match_analysis.parquet")
    stats.to_parquet(out_dir / "champion_role_stats.parquet")
    mp = pytest.MonkeyPatch()
    mp.setattr(engine_mod, "OUTPUT_DIR", out_dir)
    mp.setattr(engine_mod, "CHECKPOINT_PATH", out_dir / "missing.pt")
    eng = engine_mod.FastDraftEngine()
    mp.undo()
    return eng


def test_wilson_ci_bounds():
    lo, hi = engine_mod.wilson_ci(50, 100)
    assert 0.40 < lo < 0.5 < hi < 0.60
    assert engine_mod.wilson_ci(0, 0) == (0.0, 1.0)


def test_rare_off_role_pick_is_not_recommended(engine):
    assert engine.min_role_games == engine_mod.MIN_ROLE_GAMES_FLOOR
    result = engine.analyze({"top": "Aatrox", "mid": "Ahri"}, {"bot": "Jinx"}, "blue", "sup")
    names = [r["champion"] for r in result["recommendations"]]
    assert names, "expected eligible support candidates"
    assert RARE_PICK not in names
    assert set(names) <= set(POOLS["sup"])
    assert all(r["role_matches"] >= engine.min_role_games for r in result["recommendations"])
    scores = [r["score"] for r in result["recommendations"]]
    assert scores == sorted(scores, reverse=True)


def test_bans_are_capped_per_role(engine):
    result = engine.analyze({}, {"top": "Aatrox"}, "blue", "top")
    roles = [b["role"] for b in result["bans"]]
    assert roles and all(roles.count(r) <= engine_mod.MAX_BANS_PER_ROLE for r in set(roles))
    assert "top" not in roles  # enemy top is already locked
    full = {r: POOLS[r][0] for r in ROLES}
    assert engine.analyze({}, full, "blue", "top")["bans"] == []


def test_input_is_sanitized(engine):
    result = engine.analyze(
        {"top": "Ahri", "mid": "Not A Champion", "xyz": "Jinx"},
        {"mid": "Ahri", "bot": 42},
        active_side="green", active_role="carry", mode="bogus", patch="1.0",
    )
    assert result["draft"]["blue"] == {"top": "Ahri", "jng": "", "mid": "", "bot": "", "sup": ""}
    assert result["draft"]["red"]["mid"] == ""  # duplicate of Blue's Ahri dropped
    assert result["active"] == {"side": "blue", "role": "sup"}
    assert result["mode"] == engine_mod.MODE_AUTO
    assert result["patch"] == engine_mod.ALL_PATCHES


def test_statistics_are_consistent(engine):
    result = engine.analyze({"mid": "Ahri"}, {}, "blue", "top", mode=engine_mod.MODE_EXACT, patch="16.1")
    assert result["scoped_matches"] == N_MATCHES // 2
    assert 0 < result["similar_matches"] <= result["scoped_matches"]
    assert result["ci_low"] <= result["observed_blue_wr"] <= result["ci_high"]
    assert result["lead_conversion_n"] + result["comeback_n"] <= result["similar_matches"]
    for side in ("blue", "red"):
        assert sum(result["arch_dist"][side].values()) == pytest.approx(100, abs=0.5)
    for obj in result["objectives"].values():
        if obj["observed"]:
            assert obj["blue_first"] + obj["red_first"] == pytest.approx(1.0, abs=1e-3)


def test_tied_archetypes_are_mixed_not_first_label(engine):
    # Rows whose leading archetype count is tied must not be attributed to Engage.
    result = engine.analyze({}, {}, "blue", "top")
    assert "Mixed" in result["arch_dist"]["blue"] or "Mixed" in result["arch_dist"]["red"]


def test_missing_gold_is_not_treated_as_zero(engine):
    result = engine.analyze({}, {}, "blue", "top")
    assert result["gold_curve_n"][0] == N_MATCHES
    assert result["gold_curve_n"][5] == N_MATCHES - N_MATCHES // 5
    assert result["gold_curve_n"][1] == N_MATCHES - len(NO_GOLD10)
    # Matches with unknown gold@10 are neither "ahead" nor "behind".
    assert result["lead_conversion_n"] + result["comeback_n"] == N_MATCHES - len(NO_GOLD10)


def test_server_derived_numbers(engine):
    result = engine.analyze({"mid": "Ahri"}, {}, "blue", "top")
    assert result["observed_red_wr"] == pytest.approx(1 - result["observed_blue_wr"], abs=1e-4)
    expected = (result["observed_blue_wr"] - result["baseline_wr"]) * 100
    assert result["wr_delta_pts"] == pytest.approx(expected, abs=0.1)


def test_synergy_and_counter_lift_remove_individual_strength(tmp_path):
    """An individually strong champion with no extra pair effect must get ~0 synergy lift."""
    rng = np.random.default_rng(42)
    rows = []
    for i in range(4000):
        row = {"match_id": f"L{i}", "patch": "16.2"}
        for role, pool in POOLS.items():
            b, r = rng.choice(pool, size=2, replace=False)
            row[f"blue_{role}"], row[f"red_{role}"] = b, r
        # Thresh is individually strong (~65% WR) regardless of allies.
        # Nami + Jinx have a genuine +15% synergy bonus when paired.
        p_blue = 0.5
        if row["blue_sup"] == "Thresh":
            p_blue += 0.15
        elif row["red_sup"] == "Thresh":
            p_blue -= 0.15
        if row["blue_sup"] == "Nami" and row["blue_bot"] == "Jinx":
            p_blue += 0.15
        elif row["red_sup"] == "Nami" and row["red_bot"] == "Jinx":
            p_blue -= 0.15
        row["blue_win"] = bool(rng.random() < min(0.95, max(0.05, p_blue)))
        for m in engine_mod.GOLD_MINUTES:
            row[f"gold_diff_{m}"] = 0.0
        row["blue_ahead_10"] = False
        for obj in engine_mod.OBJECTIVES:
            row[f"first_{obj}_team"] = 0
        rows.append(row)
    table = pd.DataFrame(rows)
    stats_rows = []
    for role in ROLES:
        long = pd.concat([
            pd.DataFrame({"champion": table[f"blue_{role}"], "win": table["blue_win"], "g10": 0.0}),
            pd.DataFrame({"champion": table[f"red_{role}"], "win": ~table["blue_win"], "g10": 0.0}),
        ])
        for champ, grp in long.groupby("champion"):
            stats_rows.append({
                "champion": champ, "role": role, "matches": len(grp),
                "win_rate": grp["win"].mean(), "mean_gold_diff_10": 0.0,
            })
    table.to_parquet(tmp_path / "match_analysis.parquet")
    pd.DataFrame(stats_rows).to_parquet(tmp_path / "champion_role_stats.parquet")
    mp = pytest.MonkeyPatch()
    mp.setattr(engine_mod, "OUTPUT_DIR", tmp_path)
    mp.setattr(engine_mod, "CHECKPOINT_PATH", tmp_path / "missing.pt")
    eng = engine_mod.FastDraftEngine()
    mp.undo()
    res = eng.analyze({"bot": "Jinx"}, {}, "blue", "sup")
    by_name = {r["champion"]: r for r in res["recommendations"]}
    assert abs(by_name["Thresh"]["syn_lift"]) < 3.0
    assert by_name["Nami"]["syn_lift"] > 3.0


@pytest.fixture(scope="module")
def base_url(engine):
    srv = server_mod.create_server("127.0.0.1", 0, engine=engine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _request(url: str, data: bytes | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_server_routes(base_url):
    status, body = _request(f"{base_url}/")
    assert status == 200 and b"/static/app.js" in body
    status, body = _request(f"{base_url}/api/boot")
    boot = json.loads(body)
    assert status == 200 and boot["totalMatches"] == N_MATCHES and "synWr" not in boot
    status, body = _request(f"{base_url}/api/analyze", json.dumps({"blue": {"mid": "Ahri"}}).encode())
    assert status == 200 and json.loads(body)["draft"]["blue"]["mid"] == "Ahri"


@pytest.mark.parametrize("path, data, expected", [
    ("/static/../engine.py", None, 404),
    ("/static/missing.js", None, 404),
    ("/api/analyze", b"not json", 400),
    ("/api/analyze", b"[1, 2]", 400),
    ("/api/analyze", b"[" * 5000, 400),
    ("/api/analyze", b"x" * (server_mod.MAX_BODY_BYTES + 1), 413),
])
def test_server_rejects_bad_requests(base_url, path, data, expected):
    assert _request(f"{base_url}{path}", data)[0] == expected
