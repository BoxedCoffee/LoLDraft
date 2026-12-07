import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import FastDraftEngine, OUTPUT_DIR, GOLD_MINUTES, OBJECTIVES


def main() -> None:
    print("Building engine cache from Parquet...")
    cache_npz = OUTPUT_DIR / "engine_cache.npz"
    cache_meta = OUTPUT_DIR / "engine_meta.json"
    # Remove any old cache so FastDraftEngine builds fresh from Parquet
    cache_npz.unlink(missing_ok=True)
    cache_meta.unlink(missing_ok=True)

    eng = FastDraftEngine()

    arrays = {
        "draft_mat": eng.draft_mat,
        "patches": eng.patches.astype("U12"),
        "blue_win": eng.blue_win,
        "gold10_known": eng.gold10_known,
        "blue_ahead_10": eng.blue_ahead_10,
        "champ_arch_mask": eng.champ_arch_mask,
        "lane_games": eng.lane_games,
        "lane_wins": eng.lane_wins,
        "lane_gold": eng.lane_gold,
        "lane_gold_n": eng.lane_gold_n,
        "syn_games": eng.syn_games,
        "syn_wins": eng.syn_wins,
        "cnt_games": eng.cnt_games,
        "cnt_wins": eng.cnt_wins,
        "champ_wr": eng.champ_wr,
    }
    for m in GOLD_MINUTES:
        arrays[f"gold_{m}"] = eng.gold[m]
    for o in OBJECTIVES:
        arrays[f"obj_{o}"] = eng.obj_team[o]

    np.savez_compressed(cache_npz, **arrays)

    meta = {
        "total_matches": eng.total_matches,
        "all_champions": eng.all_champions,
        "unique_patches": eng.unique_patches,
        "min_role_games": eng.min_role_games,
        "role_stats_map": eng.role_stats_map,
        "global_blue_wr": eng.global_blue_wr,
    }
    cache_meta.write_text(json.dumps(meta), encoding="utf-8")
    print(f"Wrote {cache_npz} ({cache_npz.stat().st_size / 1e6:.2f} MB) and {cache_meta}")


if __name__ == "__main__":
    main()
