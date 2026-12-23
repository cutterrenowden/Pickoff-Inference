from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from src.mlb_data import download_savant_clip
from src.pose import PitcherPoseExtractor, HALPE26_NAMES, add_biomechanical_features

LHP_FEATURE_NAMES = [
    "Lead Knee Lift (torso)",
    "Hip Width Δx (torso)",
    "Shoulder Width Δx (torso)",
    "Lead Foot Angle (rad)",
    "Back Foot Angle (rad)",
    "Lead Ankle Δx (torso)",
]


def select_lhp_candidates(
    events_df: pd.DataFrame,
    max_pickoff_candidates: int = 18,
    max_pitch_candidates: int = 18,
    seed: int = 42,
) -> pd.DataFrame:
    """Select candidate pickoffs + matched same-game stretch pitches per pitcher."""
    rng = np.random.default_rng(seed)
    selected = []

    for pid, grp in events_df.groupby("pitcher_id"):
        pos = grp[grp["action"] == "pickoff_1b"].drop_duplicates("play_id")
        if len(pos) > max_pickoff_candidates:
            pos = pos.sample(n=max_pickoff_candidates, random_state=int(rng.integers(1e6)))

        # Prefer stretch pitches from the exact same games/PAs as pickoffs
        po_games = set(pos["game_pk"])
        po_pas = set(zip(pos["game_pk"], pos["at_bat_index"]))
        pitches = grp[grp["action"] == "pitch"].drop_duplicates("play_id").copy()
        pitches["same_pa"] = [
            (g, ab) in po_pas for g, ab in zip(pitches["game_pk"], pitches["at_bat_index"])
        ]
        pitches["same_game"] = pitches["game_pk"].isin(po_games)
        # Take at most 2 pitches per PA so we sample diverse plate appearances
        pitches = pitches.sample(frac=1.0, random_state=int(rng.integers(1e6)))
        pitches = pitches.sort_values(["same_pa", "same_game"], ascending=False)
        pitches = pitches.groupby(["game_pk", "at_bat_index"], sort=False).head(2).head(max_pitch_candidates)

        selected.append(pos)
        selected.append(pitches.drop(columns=["same_pa", "same_game"]))

    out = pd.concat(selected, ignore_index=True)
    return out.sort_values(["pitcher_id", "action", "game_date"]).reset_index(drop=True)


def _extract_lhp_channels(pose_df: pd.DataFrame, t_grid: np.ndarray) -> np.ndarray:
    """Interpolate the 6 LHP biomechanical channels onto a uniform t_grid."""
    t_raw = pose_df["t_aligned"].to_numpy()
    order = np.argsort(t_raw)
    t_raw = t_raw[order]

    raw_channels = [
        pose_df["right_knee_lift"].to_numpy()[order],
        pose_df["hip_dx"].to_numpy()[order],
        pose_df["shoulder_dx"].to_numpy()[order],
        np.radians(pose_df["right_foot_angle"].to_numpy()[order]),
        np.radians(pose_df["left_foot_angle"].to_numpy()[order]),
        pose_df["right_ankle_dx"].to_numpy()[order],
    ]
    return np.column_stack([np.interp(t_grid, t_raw, ch) for ch in raw_channels])


def build_lhp_cohort(
    events_path: Path,
    videos_dir: Path,
    clips_cache_dir: Path,
    manifest_path: Path,
    dataset_path: Path,
    max_pickoffs_keep: int = 12,
    max_pitches_keep: int = 15,
    t_end: float = 0.70,
    n_time: int = 22,
) -> tuple[pd.DataFrame, dict]:
    """Download, extract CoreML Halpe-26 poses, QC-filter, and build aligned tensor dataset."""
    if manifest_path.exists() and dataset_path.exists():
        manifest = pd.read_parquet(manifest_path)
        data = dict(np.load(dataset_path, allow_pickle=True))
        return manifest, data

    events = pd.read_parquet(events_path)
    cands = select_lhp_candidates(events, max_pickoff_candidates=15, max_pitch_candidates=18)
    videos_dir.mkdir(parents=True, exist_ok=True)
    clips_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parallel download of candidate clips
    def _dl(row):
        pid = row["play_id"]
        out = videos_dir / f"{row['pitcher_id']}_{row['action']}_{pid[:8]}.mp4"
        try:
            download_savant_clip(pid, out)
            return str(out)
        except Exception:
            return None

    rows_list = cands.to_dict("records")
    with ThreadPoolExecutor(max_workers=6) as ex:
        paths = list(tqdm(ex.map(_dl, rows_list), total=len(rows_list), desc="Downloading clips"))
    cands["video_path"] = paths

    # 2. CoreML RTMPose-x extraction with per-clip caching and strict QC
    extractor = PitcherPoseExtractor(use_coreml=True)
    body_cols = [f"{n}_conf" for n in HALPE26_NAMES[:20]]
    foot_cols = [f"{n}_conf" for n in HALPE26_NAMES[20:]]
    t_grid = np.linspace(0.0, t_end, n_time)

    manifest_rows = []
    kept_X, kept_y, kept_pid, kept_play_ids = [], [], [], []
    kept_counts = {}  # (pitcher_id, action) -> count

    for row in tqdm(cands.to_dict("records"), desc="Extracting CoreML poses"):
        key = (int(row["pitcher_id"]), row["action"])
        limit = max_pickoffs_keep if row["action"] == "pickoff_1b" else max_pitches_keep
        if kept_counts.get(key, 0) >= limit:
            continue

        vpath = row["video_path"]
        rec = {
            "pitcher_id": int(row["pitcher_id"]),
            "pitcher_name": row["pitcher_name"],
            "game_pk": int(row["game_pk"]),
            "game_date": row["game_date"],
            "action": row["action"],
            "play_id": row["play_id"],
            "prior_disengagements": int(row["prior_disengagements"]),
            "qc_passed": False,
            "reject_reason": "",
            "frames": 0,
            "body_conf": np.nan,
            "foot_conf": np.nan,
            "pre_motion_s": np.nan,
            "post_motion_s": np.nan,
        }
        if not vpath:
            rec["reject_reason"] = "download_failed"
            manifest_rows.append(rec)
            continue

        cache_file = clips_cache_dir / f"{row['play_id']}.parquet"
        try:
            pose_df = extractor.extract_clip(Path(vpath), cache_path=cache_file, stride=2)
            if not pose_df.empty:
                pose_df = add_biomechanical_features(pose_df)
        except Exception as e:
            rec["reject_reason"] = f"extract_error:{type(e).__name__}"
            manifest_rows.append(rec)
            continue

        if len(pose_df) < 25:
            rec["reject_reason"] = "too_few_frames"
            manifest_rows.append(rec)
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

        # Quality gates: center-field full motion with clean set position & reliable feet
        if body_conf < 0.72:
            rec["reject_reason"] = "low_body_conf"
        elif foot_conf < 0.60:
            rec["reject_reason"] = "low_foot_conf"
        elif pre_s < 0.20:
            rec["reject_reason"] = "no_set_position"
        elif post_s < t_end:
            rec["reject_reason"] = "short_post_motion"
        else:
            rec["qc_passed"] = True
            X_clip = _extract_lhp_channels(pose_df, t_grid)
            # Final sanity guard against extreme keypoint spikes or noisy t=0 onset
            if np.max(np.abs(X_clip[:, [0, 1, 2, 5]])) > 4.0 or np.max(np.abs(X_clip[:, [3, 4]])) > 6.5:
                rec["qc_passed"] = False
                rec["reject_reason"] = "spike_outlier"
            elif abs(float(X_clip[0, 0])) > 0.15:
                rec["qc_passed"] = False
                rec["reject_reason"] = "onset_outlier"
            else:
                kept_X.append(X_clip)
                kept_y.append(1 if row["action"] == "pickoff_1b" else 0)
                kept_pid.append(int(row["pitcher_id"]))
                kept_play_ids.append(row["play_id"])
                kept_counts[key] = kept_counts.get(key, 0) + 1

        manifest_rows.append(rec)

    manifest = pd.DataFrame(manifest_rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(manifest_path, index=False)

    # Encode pitcher indices deterministically
    unique_pids = sorted(set(kept_pid))
    pid_to_idx = {pid: i for i, pid in enumerate(unique_pids)}
    pid_to_name = dict(zip(events["pitcher_id"], events["pitcher_name"]))
    pitcher_names = np.array([pid_to_name[pid] for pid in unique_pids])

    dataset = {
        "X": np.stack(kept_X, axis=0).astype(np.float32),
        "y": np.array(kept_y, dtype=np.int32),
        "pitcher_idx": np.array([pid_to_idx[pid] for pid in kept_pid], dtype=np.int32),
        "pitcher_ids": np.array(unique_pids, dtype=np.int64),
        "pitcher_names": pitcher_names,
        "play_ids": np.array(kept_play_ids),
        "t_grid": t_grid.astype(np.float32),
        "feature_names": np.array(LHP_FEATURE_NAMES),
    }
    np.savez_compressed(dataset_path, **dataset)
    return manifest, dataset
