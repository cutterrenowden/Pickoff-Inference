"""Background extractor for all 2026 regular LHP starters (>= 15 GS & >= 90 IP, home games).

Resumable at every stage:
  1. Caches 2026 home stretch events -> data/raw/lhp_2026_all_home_events.parquet
  2. Caches per-clip Halpe-26 poses  -> data/processed/lhp_2026_clips/<play_id>.parquet
  3. Deletes temporary MP4s immediately after pose extraction to keep disk usage minimal
  4. Writes final cohort dataset     -> data/processed/lhp_2026_manifest.parquet
                                     -> data/processed/lhp_2026_dataset.npz
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import requests
import statsapi

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.mlb_data import extract_game_events, download_savant_clip
from src.pose import PitcherPoseExtractor, HALPE26_NAMES, add_biomechanical_features
from src.cohort import LHP_FEATURE_NAMES, select_lhp_candidates, _extract_lhp_channels


def fetch_2026_lhp_starters(min_gs: int = 15, min_ip: float = 90.0) -> pd.DataFrame:
    """Query MLB Stats API for all 2026 regular-season LHP starters."""
    r = requests.get(
        "https://statsapi.mlb.com/api/v1/stats",
        params={
            "stats": "season", "group": "pitching", "season": 2026,
            "gameType": "R", "playerPool": "ALL", "limit": 600, "sortStat": "inningsPitched",
        },
        timeout=25,
    ).json()
    splits = r["stats"][0]["splits"]
    cand_ids, info = [], {}
    for s in splits:
        st = s["stat"]
        ip = float(st.get("inningsPitched", 0))
        gs = int(st.get("gamesStarted", 0))
        if gs >= min_gs and ip >= min_ip:
            pid = int(s["player"]["id"])
            cand_ids.append(pid)
            info[pid] = {
                "pitcher_id": pid,
                "pitcher_name": s["player"]["fullName"],
                "team_name": s["team"]["name"],
                "gs": gs,
                "ip": ip,
            }

    rows = []
    for i in range(0, len(cand_ids), 50):
        batch = ",".join(str(x) for x in cand_ids[i : i + 50])
        pr = requests.get(f"https://statsapi.mlb.com/api/v1/people?personIds={batch}", timeout=25).json()
        for p in pr["people"]:
            if p.get("pitchHand", {}).get("code") == "L":
                rows.append(info[int(p["id"])])

    df = pd.DataFrame(rows).sort_values("ip", ascending=False).reset_index(drop=True)
    return df


def fetch_home_events_2026(starters: pd.DataFrame, cache_path: Path) -> pd.DataFrame:
    """Fetch all 2026 home-game runner-on-1B stretch events for the starter cohort."""
    if cache_path.exists():
        print(f"[Events] Loaded cached {cache_path}", flush=True)
        return pd.read_parquet(cache_path)

    pid_set = set(starters["pitcher_id"].astype(int))
    home_games = {}  # game_pk -> game_date

    print(f"[Events] Fetching 2026 home game logs for {len(pid_set)} LHP starters...", flush=True)
    for pid in starters["pitcher_id"].astype(int):
        try:
            r = requests.get(
                f"https://statsapi.mlb.com/api/v1/people/{pid}/stats",
                params={"stats": "gameLog", "group": "pitching", "season": 2026, "gameType": "R"},
                timeout=20,
            ).json()
            splits = r.get("stats", [{}])[0].get("splits", [])
            for sp in splits:
                if sp.get("isHome"):
                    gpk = int(sp["game"]["gamePk"])
                    home_games[gpk] = sp.get("date", "")
        except Exception as e:
            print(f"  [Warn] gameLog failed for pitcher_id={pid}: {e}", flush=True)

    print(f"[Events] Pulling play-by-play for {len(home_games)} unique home games...", flush=True)
    all_rows = []
    done = 0

    def _one_game(item):
        gpk, gdate = item
        try:
            rows = extract_game_events(gpk, gdate)
            return [r for r in rows if r.get("pitcher_id") in pid_set and r.get("play_id")]
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_one_game, it) for it in home_games.items()]
        for f in as_completed(futs):
            all_rows.extend(f.result())
            done += 1
            if done % 100 == 0 or done == len(home_games):
                print(f"  [Events] {done}/{len(home_games)} games parsed ({len(all_rows)} events)", flush=True)

    df = pd.DataFrame(all_rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    n_po = int((df["action"] == "pickoff_1b").sum())
    print(f"[Events] Saved {len(df)} stretch events ({n_po} pickoffs) -> {cache_path}", flush=True)
    return df


def main():
    t_start = time.time()
    raw_dir = REPO_ROOT / "data" / "raw"
    proc_dir = REPO_ROOT / "data" / "processed"
    clips_dir = proc_dir / "lhp_2026_clips"
    tmp_vid_dir = REPO_ROOT / "data" / "videos" / "tmp_2026"
    events_path = raw_dir / "lhp_2026_all_home_events.parquet"
    starters_path = raw_dir / "lhp_2026_starters.parquet"
    manifest_path = proc_dir / "lhp_2026_manifest.parquet"
    dataset_path = proc_dir / "lhp_2026_dataset.npz"

    clips_dir.mkdir(parents=True, exist_ok=True)
    tmp_vid_dir.mkdir(parents=True, exist_ok=True)

    starters = fetch_2026_lhp_starters(min_gs=15, min_ip=90.0)
    starters.to_parquet(starters_path, index=False)
    print(f"[Cohort] Found {len(starters)} 2026 regular LHP starters (>=15 GS, >=90 IP)", flush=True)

    events = fetch_home_events_2026(starters, events_path)
    cands = select_lhp_candidates(events, max_pickoff_candidates=18, max_pitch_candidates=18, seed=42)
    print(
        f"[Cohort] Selected {len(cands)} candidate clips "
        f"({int((cands['action']=='pickoff_1b').sum())} pickoffs, {int((cands['action']=='pitch').sum())} pitches)",
        flush=True,
    )

    extractor = PitcherPoseExtractor(use_coreml=True)
    body_cols = [f"{n}_conf" for n in HALPE26_NAMES[:20]]
    foot_cols = [f"{n}_conf" for n in HALPE26_NAMES[20:]]
    t_end = 0.70
    t_grid = np.linspace(0.0, t_end, 22)
    max_pickoffs_keep, max_pitches_keep = 12, 15

    manifest_rows = []
    kept_X, kept_y, kept_pid, kept_play_ids = [], [], [], []
    kept_counts = {}
    processed = 0

    for row in cands.to_dict("records"):
        pid = int(row["pitcher_id"])
        act = row["action"]
        key = (pid, act)
        limit = max_pickoffs_keep if act == "pickoff_1b" else max_pitches_keep
        if kept_counts.get(key, 0) >= limit:
            continue

        play_id = row["play_id"]
        rec = {
            "pitcher_id": pid,
            "pitcher_name": row["pitcher_name"],
            "game_pk": int(row["game_pk"]),
            "game_date": row["game_date"],
            "action": act,
            "play_id": play_id,
            "prior_disengagements": int(row["prior_disengagements"]),
            "qc_passed": False,
            "reject_reason": "",
            "frames": 0,
            "body_conf": np.nan,
            "foot_conf": np.nan,
            "pre_motion_s": np.nan,
            "post_motion_s": np.nan,
        }

        cache_file = clips_dir / f"{play_id}.parquet"
        tmp_mp4 = tmp_vid_dir / f"{pid}_{act}_{play_id[:8]}.mp4"

        try:
            if cache_file.exists():
                pose_df = add_biomechanical_features(pd.read_parquet(cache_file))
            else:
                download_savant_clip(play_id, tmp_mp4)
                pose_df = extractor.extract_clip(tmp_mp4, cache_path=cache_file, stride=2)
                if not pose_df.empty:
                    pose_df = add_biomechanical_features(pose_df)
                tmp_mp4.unlink(missing_ok=True)
        except Exception as e:
            tmp_mp4.unlink(missing_ok=True)
            rec["reject_reason"] = f"extract_error:{type(e).__name__}"
            manifest_rows.append(rec)
            processed += 1
            continue

        if len(pose_df) < 25:
            rec["reject_reason"] = "too_few_frames"
            manifest_rows.append(rec)
            processed += 1
            continue

        body_conf = float(pose_df[body_cols].mean().mean())
        foot_conf = float(pose_df[foot_cols].mean().mean())
        pre_s = float(-pose_df["t_aligned"].min())
        post_s = float(pose_df["t_aligned"].max())
        rec.update({
            "frames": len(pose_df),
            "body_conf": round(body_conf, 3),
            "foot_conf": round(foot_conf, 3),
            "pre_motion_s": round(pre_s, 3),
            "post_motion_s": round(post_s, 3),
        })

        if body_conf < 0.72:
            rec["reject_reason"] = "low_body_conf"
        elif foot_conf < 0.60:
            rec["reject_reason"] = "low_foot_conf"
        elif pre_s < 0.20:
            rec["reject_reason"] = "no_set_position"
        elif post_s < t_end:
            rec["reject_reason"] = "short_post_motion"
        else:
            X_clip = _extract_lhp_channels(pose_df, t_grid)
            if np.max(np.abs(X_clip[:, [0, 1, 2, 5]])) > 4.0 or np.max(np.abs(X_clip[:, [3, 4]])) > 6.5:
                rec["reject_reason"] = "spike_outlier"
            elif abs(float(X_clip[0, 0])) > 0.15:
                rec["reject_reason"] = "onset_outlier"
            else:
                rec["qc_passed"] = True
                kept_X.append(X_clip)
                kept_y.append(1 if act == "pickoff_1b" else 0)
                kept_pid.append(pid)
                kept_play_ids.append(play_id)
                kept_counts[key] = kept_counts.get(key, 0) + 1

        manifest_rows.append(rec)
        processed += 1
        if processed % 25 == 0:
            elapsed = (time.time() - t_start) / 60.0
            n_kept_po = sum(kept_y)
            n_kept_p = len(kept_y) - n_kept_po
            print(
                f"[Pose] {processed}/{len(cands)} clips processed | kept={len(kept_y)} "
                f"({n_kept_po} pickoffs, {n_kept_p} pitches) | {elapsed:.1f} min elapsed",
                flush=True,
            )
            pd.DataFrame(manifest_rows).to_parquet(manifest_path, index=False)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_parquet(manifest_path, index=False)

    unique_pids = sorted(set(kept_pid))
    pid_to_idx = {p: i for i, p in enumerate(unique_pids)}
    pid_to_name = dict(zip(events["pitcher_id"], events["pitcher_name"]))
    pitcher_names = np.array([pid_to_name[p] for p in unique_pids])

    np.savez_compressed(
        dataset_path,
        X=np.stack(kept_X, axis=0).astype(np.float32),
        y=np.array(kept_y, dtype=np.int32),
        pitcher_idx=np.array([pid_to_idx[p] for p in kept_pid], dtype=np.int32),
        pitcher_ids=np.array(unique_pids, dtype=np.int64),
        pitcher_names=pitcher_names,
        play_ids=np.array(kept_play_ids),
        t_grid=t_grid.astype(np.float32),
        feature_names=np.array(LHP_FEATURE_NAMES),
    )
    elapsed = (time.time() - t_start) / 60.0
    print(
        f"[DONE] 2026 LHP cohort finished in {elapsed:.1f} min! "
        f"{len(unique_pids)} pitchers, {len(kept_y)} QC-passed clips ({sum(kept_y)} pickoffs).",
        flush=True,
    )


if __name__ == "__main__":
    main()
