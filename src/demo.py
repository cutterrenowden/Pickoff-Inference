from pathlib import Path
import subprocess
import arviz as az
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from src.model import make_bspline_basis, standardize_trajectories, stratified_within_pitcher_split
from src.pose import BODY_EDGES, FOOT_EDGES, HALPE26_NAMES, add_biomechanical_features


# Joint indices (Halpe-26) associated with each LHP biomechanical channel
CHANNEL_JOINTS = {
    "Lead Knee Lift": [12, 14],          # right hip -> right knee
    "Hip Width Δx": [11, 12],            # left hip <-> right hip
    "Shoulder Width Δx": [5, 6],         # left shoulder <-> right shoulder
    "Lead Foot Angle": [16, 21, 23, 25], # right ankle + right foot
    "Back Foot Angle": [15, 20, 22, 24], # left ankle + left foot
    "Lead Ankle Δx": [14, 16],           # right knee -> right ankle
    "Head Turn Δx": [0, 3, 4],           # nose + left/right ear
}


def compute_clip_channel_llr(
    te_idx_pos: int,
    pitcher_j: int,
    X_te: np.ndarray,
    idata_3lvl: az.InferenceData,
    Phi: np.ndarray,
    max_draws: int = 200,
) -> np.ndarray:
    """Compute strictly-causal per-channel cumulative LLR curves (D, T) for one held-out clip."""
    post = idata_3lvl.posterior
    w_all = post["w"].stack(s=("chain", "draw")).transpose("s", "pitcher", "feature", "basis").values
    d_all = post["delta"].stack(s=("chain", "draw")).transpose("s", "pitcher", "feature", "basis").values
    gam_all = post["gamma"].stack(s=("chain", "draw")).transpose("s", "feature").values
    rho_all = post["rho"].stack(s=("chain", "draw")).transpose("s", "feature").values
    sig_all = post["sigma"].stack(s=("chain", "draw")).transpose("s", "feature").values

    step = max(1, len(gam_all) // max_draws)
    w_all, d_all = w_all[::step], d_all[::step]
    gam_all, rho_all, sig_all = gam_all[::step], rho_all[::step], sig_all[::step]
    S = len(gam_all)
    T, D = X_te.shape[1], X_te.shape[2]
    dist_mat = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    Phi_gram = Phi @ Phi.T
    eye = np.eye(T) * 1e-5
    c_half = -0.5 * np.log(2.0 * np.pi)

    llr_ch = np.zeros((D, T))
    for d in range(D):
        mu0 = np.einsum("tk,sk->st", Phi, w_all[:, pitcher_j, d, :])
        mu1 = np.einsum("tk,sk->st", Phi, w_all[:, pitcher_j, d, :] + d_all[:, pitcher_j, d, :])
        cll0 = np.empty((S, T))
        cll1 = np.empty((S, T))
        for s in range(S):
            ar_var = (sig_all[s, d] ** 2) / (1.0 - rho_all[s, d] ** 2)
            L = np.linalg.cholesky((gam_all[s, d] ** 2) * Phi_gram + ar_var * (rho_all[s, d] ** dist_mat) + eye)
            ld = np.log(np.diag(L))
            z0 = solve_triangular(L, X_te[te_idx_pos, :, d] - mu0[s], lower=True)
            z1 = solve_triangular(L, X_te[te_idx_pos, :, d] - mu1[s], lower=True)
            cll0[s] = np.cumsum(c_half - ld - 0.5 * z0 ** 2)
            cll1[s] = np.cumsum(c_half - ld - 0.5 * z1 ** 2)
        llr_ch[d] = logsumexp(cll1, axis=0) - logsumexp(cll0, axis=0)
    return llr_ch


def _compute_crop_box(df: pd.DataFrame, W: int, H: int, out_w: int = 640, out_h: int = 400) -> tuple[int, int, int, int]:
    """Compute a stable zoomed bounding box centered tightly on the pitcher's skeleton."""
    sub = df[df["t_aligned"].between(-0.4, 0.8)]
    if len(sub) < 5:
        sub = df
    torso = float(np.hypot(sub["neck_x"] - sub["hip_center_x"], sub["neck_y"] - sub["hip_center_y"]).median())
    crop_h = int(np.clip(round(torso * 4.4), 300, min(H, 480)))
    crop_w = int(round(crop_h * (out_w / out_h)))
    crop_w = min(crop_w, W)

    cx = float(sub["hip_center_x"].median())
    cy = float(sub["hip_center_y"].median() + 0.12 * torso)
    x0 = int(np.clip(round(cx - crop_w / 2), 0, W - crop_w))
    y0 = int(np.clip(round(cy - crop_h / 2), 0, H - crop_h))
    return x0, y0, x0 + crop_w, y0 + crop_h


def _draw_pitcher_pane(
    cap: cv2.VideoCapture,
    pose_df: pd.DataFrame,
    t_now: float,
    crop_box: tuple[int, int, int, int],
    ch_llr_now: np.ndarray,
    feature_names: list[str],
    out_w: int = 640,
    out_h: int = 400,
) -> np.ndarray:
    """Extract synchronized frame, crop on pitcher, draw understated skeleton only (zero text on video)."""
    idx = int(np.argmin(np.abs(pose_df["t_aligned"].to_numpy() - t_now)))
    row = pose_df.iloc[idx]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_idx"]))
    ok, frame = cap.read()
    if not ok:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    x0, y0, x1, y1 = crop_box
    crop = frame[y0:y1, x0:x1]
    sx = out_w / (x1 - x0)
    sy = out_h / (y1 - y0)
    pane = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    pts = [
        (int(round((row[f"{n}_x"] - x0) * sx)), int(round((row[f"{n}_y"] - y0) * sy)))
        for n in HALPE26_NAMES
    ]
    confs = [float(row[f"{n}_conf"]) for n in HALPE26_NAMES]

    # Thin neutral skeleton
    for a, b in BODY_EDGES:
        if confs[a] >= 0.35 and confs[b] >= 0.35:
            cv2.line(pane, pts[a], pts[b], (220, 220, 220), 1, cv2.LINE_AA)
    for a, b in FOOT_EDGES:
        if confs[a] >= 0.35 and confs[b] >= 0.35:
            cv2.line(pane, pts[a], pts[b], (210, 210, 210), 1, cv2.LINE_AA)

    # Subtle muted highlight on joints actively signaling a pickoff or pitch
    if t_now >= 0.02:
        for d, fn in enumerate(feature_names):
            val = float(ch_llr_now[d])
            if abs(val) < 1.0:
                continue
            j_ids = CHANNEL_JOINTS.get(fn, [])
            hl_color = (58, 68, 184) if val > 0 else (156, 110, 59)  # muted brick red / steel blue (BGR)
            radius = 6 if abs(val) >= 2.5 else 5
            if len(j_ids) == 2 and confs[j_ids[0]] >= 0.35 and confs[j_ids[1]] >= 0.35:
                cv2.line(pane, pts[j_ids[0]], pts[j_ids[1]], hl_color, 3, cv2.LINE_AA)
            for ji in j_ids:
                if confs[ji] >= 0.35:
                    cv2.circle(pane, pts[ji], radius, hl_color, -1, cv2.LINE_AA)
    return pane


def _render_header_strip(
    pitcher_name: str,
    t_now: float,
    p0_now: float,
    p1_now: float,
    width: int = 1280,
    height: int = 72,
) -> np.ndarray:
    """Clean editorial white header: one sentence title, centered time, blue/red per-clip odds."""
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("#ffffff")
    t_disp = 0.0 if abs(t_now) < 1e-4 else t_now

    # Top row: one instance of pitcher name + sentence-style unseen clips (no dashes, no parentheses)
    fig.text(
        0.50, 0.76,
        f"{pitcher_name}: predicting pickoffs on unseen clips",
        va="center", ha="center", fontsize=11.5, color="#111111", fontweight="bold",
    )
    # Second row: centered time right between the two clip labels
    fig.text(
        0.50, 0.28,
        f"t = {t_disp:+.2f} s",
        va="center", ha="center", fontsize=10.0, color="#444444",
    )
    # Left clip label (centered over left half, muted steel blue)
    fig.text(
        0.25, 0.28,
        f"Pitch   {100.0 * p0_now:.1f}% pickoff chance",
        va="center", ha="center", fontsize=10.2, color="#3b6e9c", fontweight="bold",
    )
    # Right clip label (centered over right half, muted brick red)
    fig.text(
        0.75, 0.28,
        f"Pickoff   {100.0 * p1_now:.1f}% pickoff chance",
        va="center", ha="center", fontsize=10.2, color="#b8443a", fontweight="bold",
    )

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    plt.close(fig)
    bgr = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
    if bgr.shape[1] != width or bgr.shape[0] != height:
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return bgr


def _render_dashboard_strip(
    t_grid: np.ndarray,
    t_now: float,
    p_pitch_curve: np.ndarray,
    p_pick_curve: np.ndarray,
    pi_pitch: float,
    pi_pick: float,
    llr_pitch_now: np.ndarray,
    llr_pick_now: np.ndarray,
    feature_names: list[str],
    pitcher_name: str,
    width: int = 1280,
    height: int = 300,
) -> np.ndarray:
    """Render plain white Matplotlib strip (Pickoff chance curve + active measurement signals)."""
    dpi = 100
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(width / dpi, height / dpi), dpi=dpi,
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )
    fig.patch.set_facecolor("#ffffff")
    col_pick = "#b8443a"
    col_pitch = "#3b6e9c"

    t_full = np.concatenate(([-0.30, -0.01], t_grid))
    p0_full = np.concatenate(([pi_pitch, pi_pitch], p_pitch_curve)) * 100.0
    p1_full = np.concatenate(([pi_pick, pi_pick], p_pick_curve)) * 100.0
    p0_now = float(np.interp(t_now, t_full, p0_full))
    p1_now = float(np.interp(t_now, t_full, p1_full))

    # Left panel: plain causal curve (no future ghost lines, no background shading)
    ymax = max(35.0, min(100.0, float(max(p1_full.max(), p0_full.max())) * 1.22))
    ax1.set_facecolor("#ffffff")
    ax1.axvline(0.0, color="#888888", lw=0.9, ls="--")
    ax1.axvline(0.43, color="#bbbbbb", lw=0.9, ls=":")
    ax1.text(0.0, ymax * 1.02, "Motion starts", fontsize=8, color="#666666", ha="center", va="bottom")
    ax1.text(0.43, ymax * 1.02, "Peak leg lift", fontsize=8, color="#777777", ha="center", va="bottom")

    mask = t_full <= t_now + 1e-6
    t_hist = np.append(t_full[mask], t_now)
    p1_hist = np.append(p1_full[mask], p1_now)
    p0_hist = np.append(p0_full[mask], p0_now)
    ax1.plot(t_hist, p1_hist, color=col_pick, lw=2.2, label=f"Pickoff: {p1_now:.1f}%")
    ax1.plot(t_hist, p0_hist, color=col_pitch, lw=2.2, label=f"Pitch: {p0_now:.1f}%")
    ax1.scatter([t_now, t_now], [p1_now, p0_now], color=[col_pick, col_pitch], s=36, zorder=5)

    ax1.set_xlim(-0.30, 0.68)
    ax1.set_ylim(-2.0, ymax)
    ax1.set_xlabel("Seconds after motion starts", fontsize=9, color="#333333")
    ax1.set_ylabel("Predicted pickoff chance (%)", fontsize=9, color="#333333")
    ax1.set_title("Predicted pickoff chance", fontsize=10, color="#111111", pad=16)
    ax1.legend(loc="upper left", fontsize=8.4, frameon=False)
    ax1.grid(axis="y", color="#eeeeee", lw=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#cccccc")
    ax1.spines["bottom"].set_color("#cccccc")

    # Right panel: plain horizontal bars for per-measurement signal strength
    ax2.set_facecolor("#ffffff")
    y_pos = np.arange(len(feature_names))[::-1]
    h = 0.34
    v1 = llr_pick_now if t_now >= 0.0 else np.zeros_like(llr_pick_now)
    v0 = llr_pitch_now if t_now >= 0.0 else np.zeros_like(llr_pitch_now)

    ax2.axvline(0.0, color="#666666", lw=0.9)
    ax2.barh(y_pos + h / 2, v1, height=h, color=col_pick, alpha=0.85, label="Pickoff clip")
    ax2.barh(y_pos - h / 2, v0, height=h, color=col_pitch, alpha=0.85, label="Pitch clip")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(feature_names, fontsize=8.8, color="#333333")
    lim = max(5.5, float(max(np.abs(v1).max(), np.abs(v0).max())) * 1.18)
    lim = min(lim, 11.5)
    ax2.set_xlim(-lim, lim)
    ax2.set_xlabel("Signal direction (negative = pitch, positive = pickoff)", fontsize=8.6, color="#333333")
    ax2.set_title("Signal by measurement", fontsize=10, color="#111111", pad=16)
    ax2.grid(axis="x", color="#eeeeee", lw=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#cccccc")
    ax2.spines["bottom"].set_color("#cccccc")

    fig.subplots_adjust(left=0.06, right=0.985, top=0.82, bottom=0.20, wspace=0.33)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    plt.close(fig)
    bgr = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
    if bgr.shape[1] != width or bgr.shape[0] != height:
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return bgr


def render_side_by_side_demo(
    pitcher_name: str,
    pitch_play_id_prefix: str,
    pickoff_play_id_prefix: str,
    out_video_path: Path,
    storyboard_path: Path,
    data_dir: Path = Path("data"),
    out_fps: float = 30.0,
    slow_factor: int = 4,
) -> tuple[Path, Path]:
    """Render clean, plain slow-motion side-by-side MP4 demo + 3-frame storyboard PNG for an unseen clip pair."""
    proc = data_dir / "processed"
    ds = np.load(proc / "lhp_cohort_dataset.npz", allow_pickle=True)
    v2 = np.load(proc / "lhp_v2_eval.npz", allow_pickle=True)
    X, y, pidx = ds["X"], ds["y"], ds["pitcher_idx"]
    t_grid = ds["t_grid"]
    fnames = [f.split("(")[0].strip() for f in ds["feature_names"]]
    play_ids = list(ds["play_ids"])
    Phi = make_bspline_basis(t_grid, n_basis=6, degree=3)

    tr_idx, te_idx = stratified_within_pitcher_split(y, pidx, test_frac=0.25, seed=42)
    _, X_te, _ = standardize_trajectories(X[tr_idx], X[te_idx])
    idata_3lvl = az.from_netcdf(proc / "lhp_within_3level_idata.nc")

    beta = float(v2["beta_oof"])
    pi_te = v2["pi_te"]
    llr_te = v2["llr_te"]
    logit_prior = np.log(np.clip(pi_te, 1e-4, 1 - 1e-4) / (1 - np.clip(pi_te, 1e-4, 1 - 1e-4)))
    probs_te = 1.0 / (1.0 + np.exp(-(logit_prior[:, None] + beta * llr_te)))

    gi0 = [i for i, p in enumerate(play_ids) if pitch_play_id_prefix in p][0]
    gi1 = [i for i, p in enumerate(play_ids) if pickoff_play_id_prefix in p][0]
    k0 = int(np.where(te_idx == gi0)[0][0])
    k1 = int(np.where(te_idx == gi1)[0][0])
    j = int(pidx[gi1])

    llr_ch0 = compute_clip_channel_llr(k0, j, X_te, idata_3lvl, Phi)
    llr_ch1 = compute_clip_channel_llr(k1, j, X_te, idata_3lvl, Phi)

    vid_dir = data_dir / "videos" / "lhp_cohort"
    v0_path = next(vid_dir.glob(f"*{pitch_play_id_prefix}*.mp4"))
    v1_path = next(vid_dir.glob(f"*{pickoff_play_id_prefix}*.mp4"))
    df0 = add_biomechanical_features(pd.read_parquet(proc / "lhp_clips" / f"{play_ids[gi0]}.parquet"))
    df1 = add_biomechanical_features(pd.read_parquet(proc / "lhp_clips" / f"{play_ids[gi1]}.parquet"))

    cap0 = cv2.VideoCapture(str(v0_path))
    cap1 = cv2.VideoCapture(str(v1_path))
    W0, H0 = int(cap0.get(3)), int(cap0.get(4))
    W1, H1 = int(cap1.get(3)), int(cap1.get(4))
    crop0 = _compute_crop_box(df0, W0, H0)
    crop1 = _compute_crop_box(df1, W1, H1)

    t_timeline = np.round(np.arange(-0.30, 0.67, 1.0 / 30.0), 4)
    key_times = {0.00: None, 0.30: None, 0.60: None}

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_video_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (1280, 772))

    last_frame = None
    for t_raw in t_timeline:
        t_now = 0.0 if abs(t_raw) < 1e-4 else float(t_raw)
        p0_now = float(np.interp(t_now, np.concatenate(([-0.30, -0.01], t_grid)), np.concatenate(([pi_te[k0], pi_te[k0]], probs_te[k0]))))
        p1_now = float(np.interp(t_now, np.concatenate(([-0.30, -0.01], t_grid)), np.concatenate(([pi_te[k1], pi_te[k1]], probs_te[k1]))))
        ch0_now = np.array([float(np.interp(t_now, t_grid, llr_ch0[d])) for d in range(len(fnames))]) if t_now >= 0 else np.zeros(len(fnames))
        ch1_now = np.array([float(np.interp(t_now, t_grid, llr_ch1[d])) for d in range(len(fnames))]) if t_now >= 0 else np.zeros(len(fnames))

        header = _render_header_strip(pitcher_name, t_now, p0_now, p1_now, height=72)
        pane0 = _draw_pitcher_pane(cap0, df0, t_now, crop0, ch0_now, fnames)
        pane1 = _draw_pitcher_pane(cap1, df1, t_now, crop1, ch1_now, fnames)
        top = np.hstack([pane0, pane1])
        cv2.line(top, (640, 0), (640, 400), (255, 255, 255), 3)

        bottom = _render_dashboard_strip(
            t_grid, t_now, probs_te[k0], probs_te[k1], float(pi_te[k0]), float(pi_te[k1]),
            ch0_now, ch1_now, fnames, pitcher_name, height=300,
        )
        frame_full = np.vstack([header, top, bottom])
        for _ in range(slow_factor):
            writer.write(frame_full)
        last_frame = frame_full

        if abs(t_now - 0.30) < 0.017:
            for _ in range(int(round(out_fps * 0.6))):
                writer.write(frame_full)

        for kt in key_times:
            if key_times[kt] is None and abs(t_now - kt) < 0.018:
                key_times[kt] = frame_full.copy()

    if last_frame is not None:
        for _ in range(int(round(out_fps * 0.8))):
            writer.write(last_frame)

    writer.release()
    cap0.release()
    cap1.release()

    # Browser-playable standard 30 fps H.264 Main profile
    subprocess.run(
        [
            "/opt/homebrew/bin/ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_path),
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(out_video_path),
        ],
        check=True,
    )
    raw_path.unlink(missing_ok=True)

    frames_rgb = []
    for kt in (0.00, 0.30, 0.60):
        fr = key_times[kt]
        if fr is not None:
            frames_rgb.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    if frames_rgb:
        div = np.full((6, 1280, 3), 220, dtype=np.uint8)
        sheet = np.vstack([frames_rgb[0], div, frames_rgb[1], div, frames_rgb[2]])
        storyboard_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(storyboard_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    return out_video_path, storyboard_path


def _render_grid_top_header(
    pitcher_name: str,
    t_now: float,
    width: int = 1280,
    height: int = 66,
) -> np.ndarray:
    """Clean editorial white header for 3-vs-3 grid: one sentence title + centered time + row 1 label."""
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("#ffffff")
    t_disp = 0.0 if abs(t_now) < 1e-4 else t_now
    fig.text(
        0.50, 0.74,
        f"{pitcher_name}: comparing three test pitches and three test pickoffs",
        va="center", ha="center", fontsize=11.2, color="#111111", fontweight="bold",
    )
    fig.text(0.50, 0.24, f"t = {t_disp:+.2f} s", va="center", ha="center", fontsize=9.8, color="#444444")
    fig.text(0.012, 0.24, "Three test pitches", va="center", ha="left", fontsize=9.8, color="#3b6e9c", fontweight="bold")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    plt.close(fig)
    bgr = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
    if bgr.shape[1] != width or bgr.shape[0] != height:
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return bgr


def _render_row_label_strip(
    left_text: str,
    color: str = "#b8443a",
    width: int = 1280,
    height: int = 30,
) -> np.ndarray:
    """Plain white space above the second video row."""
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("#ffffff")
    fig.text(0.012, 0.50, left_text, va="center", ha="left", fontsize=9.8, color=color, fontweight="bold")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    plt.close(fig)
    bgr = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
    if bgr.shape[1] != width or bgr.shape[0] != height:
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return bgr


def _draw_grid_cell(
    cap: cv2.VideoCapture,
    pose_df: pd.DataFrame,
    t_now: float,
    crop_box: tuple[int, int, int, int],
    highlight_joints: list[int],
    hl_color_bgr: tuple[int, int, int],
    out_w: int = 424,
    out_h: int = 240,
) -> np.ndarray:
    """Render one clean zoomed clip tile with thin skeleton and subtle tell-joint highlight."""
    idx = int(np.argmin(np.abs(pose_df["t_aligned"].to_numpy() - t_now)))
    row = pose_df.iloc[idx]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_idx"]))
    ok, frame = cap.read()
    if not ok:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    x0, y0, x1, y1 = crop_box
    crop = frame[y0:y1, x0:x1]
    sx = out_w / (x1 - x0)
    sy = out_h / (y1 - y0)
    pane = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    pts = [
        (int(round((row[f"{n}_x"] - x0) * sx)), int(round((row[f"{n}_y"] - y0) * sy)))
        for n in HALPE26_NAMES
    ]
    confs = [float(row[f"{n}_conf"]) for n in HALPE26_NAMES]

    # Body skeleton (white, matching fig_pipeline.png)
    for a, b in BODY_EDGES:
        if confs[a] >= 0.35 and confs[b] >= 0.35:
            cv2.line(pane, pts[a], pts[b], (245, 245, 245), 2, cv2.LINE_AA)
    for ji in range(5, 20):
        if confs[ji] >= 0.35:
            cv2.circle(pane, pts[ji], 2, (245, 245, 245), -1, cv2.LINE_AA)

    # Feet markers (red-orange edges + dots, matching Eduardo Rodriguez fig_pipeline.png)
    foot_bgr = (34, 87, 255)  # #FF5722 in BGR
    for a, b in FOOT_EDGES:
        if confs[a] >= 0.35 and confs[b] >= 0.35:
            cv2.line(pane, pts[a], pts[b], foot_bgr, 2, cv2.LINE_AA)
    for ji in range(20, 26):
        if confs[ji] >= 0.35:
            cv2.circle(pane, pts[ji], 3, foot_bgr, -1, cv2.LINE_AA)

    # Head markers (blue dots on nose/eyes/ears, matching Eduardo Rodriguez fig_pipeline.png)
    head_bgr = (255, 144, 30)  # #1E90FF in BGR
    for ji in range(0, 5):
        if confs[ji] >= 0.35:
            cv2.circle(pane, pts[ji], 3, head_bgr, -1, cv2.LINE_AA)

    if t_now >= 0.05 and highlight_joints:
        if len(highlight_joints) == 2 and confs[highlight_joints[0]] >= 0.35 and confs[highlight_joints[1]] >= 0.35:
            cv2.line(pane, pts[highlight_joints[0]], pts[highlight_joints[1]], hl_color_bgr, 3, cv2.LINE_AA)
        for ji in highlight_joints:
            if confs[ji] >= 0.35:
                cv2.circle(pane, pts[ji], 4, hl_color_bgr, -1, cv2.LINE_AA)
    return pane


def _render_trend_strip(
    t_grid: np.ndarray,
    t_now: float,
    pitch_vals: np.ndarray,
    pick_vals: np.ndarray,
    pitch_probs: np.ndarray,
    pick_probs: np.ndarray,
    pitch_priors: np.ndarray,
    pick_priors: np.ndarray,
    tell_title: str,
    tell_ylabel: str,
    width: int = 1280,
    height: int = 240,
    bg_pitch_vals: np.ndarray | None = None,
    bg_pick_vals: np.ndarray | None = None,
) -> np.ndarray:
    """Plain white bottom strip showing the physical tell trend (left) and pickoff odds trend (right)."""
    dpi = 100
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("#ffffff")
    col_pick = "#b8443a"
    col_pitch = "#3b6e9c"

    # Left panel: Physical tell measurement across all 3 pitches vs all 3 pickoffs (+ optional full-season faint context)
    t_m = t_grid
    mask_m = t_m <= max(t_now, 0.0) + 1e-6
    all_v = [pitch_vals, pick_vals]
    if bg_pitch_vals is not None:
        all_v.append(bg_pitch_vals)
    if bg_pick_vals is not None:
        all_v.append(bg_pick_vals)
    lo_y = min(float(v.min()) for v in all_v)
    hi_y = max(float(v.max()) for v in all_v)
    pad_y = max(0.08 * (hi_y - lo_y), 1e-3)

    ax1.set_facecolor("#ffffff")
    ax1.axvline(0.0, color="#888888", lw=0.9, ls="--")
    ax1.axvline(0.43, color="#bbbbbb", lw=0.9, ls=":")
    ax1.text(0.43, hi_y + pad_y * 1.15, "Peak leg lift", fontsize=7.8, color="#777777", ha="center", va="bottom")

    if t_now >= 0.0:
        t_h = np.append(t_m[mask_m], t_now)
        if bg_pitch_vals is not None:
            for i in range(len(bg_pitch_vals)):
                y_h = np.append(bg_pitch_vals[i, mask_m], float(np.interp(t_now, t_m, bg_pitch_vals[i])))
                ax1.plot(t_h, y_h, color=col_pitch, lw=0.75, alpha=0.16, zorder=1)
        if bg_pick_vals is not None:
            for i in range(len(bg_pick_vals)):
                y_h = np.append(bg_pick_vals[i, mask_m], float(np.interp(t_now, t_m, bg_pick_vals[i])))
                ax1.plot(t_h, y_h, color=col_pick, lw=0.75, alpha=0.18, zorder=1)
        for i in range(len(pitch_vals)):
            y_now = float(np.interp(t_now, t_m, pitch_vals[i]))
            y_h = np.append(pitch_vals[i, mask_m], y_now)
            ax1.plot(t_h, y_h, color=col_pitch, lw=2.0, alpha=0.88, zorder=3, label="3 test pitches" if i == 0 else None)
            ax1.scatter([t_now], [y_now], color=col_pitch, s=24, zorder=5)
        for i in range(len(pick_vals)):
            y_now = float(np.interp(t_now, t_m, pick_vals[i]))
            y_h = np.append(pick_vals[i, mask_m], y_now)
            ax1.plot(t_h, y_h, color=col_pick, lw=2.0, alpha=0.92, zorder=4, label="3 test pickoffs" if i == 0 else None)
            ax1.scatter([t_now], [y_now], color=col_pick, s=24, zorder=5)
    else:
        ax1.plot([], [], color=col_pitch, lw=2.0, label="3 test pitches")
        ax1.plot([], [], color=col_pick, lw=2.0, label="3 test pickoffs")

    ax1.set_xlim(-0.02, 0.68)
    ax1.set_ylim(lo_y - pad_y, hi_y + pad_y * 1.05)
    ax1.set_xlabel("Seconds after motion starts", fontsize=8.8, color="#333333")
    ax1.set_ylabel(tell_ylabel, fontsize=8.8, color="#333333")
    ax1.set_title(tell_title, fontsize=9.8, color="#222222", pad=14)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=False)
    ax1.grid(axis="y", color="#eeeeee", lw=0.8)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax1.spines[sp].set_color("#cccccc")

    # Right panel: Predicted pickoff chance (%) across all 6 unseen clips
    t_full = np.concatenate(([-0.25, -0.01], t_grid))
    p0_full = np.column_stack([pitch_priors, pitch_priors, pitch_probs]) * 100.0
    p1_full = np.column_stack([pick_priors, pick_priors, pick_probs]) * 100.0
    ymax = max(22.0, min(100.0, float(max(p0_full.max(), p1_full.max())) * 1.25))

    ax2.set_facecolor("#ffffff")
    ax2.axvline(0.0, color="#888888", lw=0.9, ls="--")
    ax2.axvline(0.43, color="#bbbbbb", lw=0.9, ls=":")
    ax2.text(0.0, ymax * 1.02, "Motion starts", fontsize=7.8, color="#666666", ha="center", va="bottom")
    ax2.text(0.43, ymax * 1.02, "Peak leg lift", fontsize=7.8, color="#777777", ha="center", va="bottom")

    mask_p = t_full <= t_now + 1e-6
    t_ph = np.append(t_full[mask_p], t_now)
    for i in range(len(p0_full)):
        y_now = float(np.interp(t_now, t_full, p0_full[i]))
        y_h = np.append(p0_full[i, mask_p], y_now)
        ax2.plot(t_ph, y_h, color=col_pitch, lw=1.9, alpha=0.82, label="3 test pitches" if i == 0 else None)
        ax2.scatter([t_now], [y_now], color=col_pitch, s=24, zorder=5)
    for i in range(len(p1_full)):
        y_now = float(np.interp(t_now, t_full, p1_full[i]))
        y_h = np.append(p1_full[i, mask_p], y_now)
        ax2.plot(t_ph, y_h, color=col_pick, lw=1.9, alpha=0.88, label="3 test pickoffs" if i == 0 else None)
        ax2.scatter([t_now], [y_now], color=col_pick, s=24, zorder=5)

    ax2.set_xlim(-0.25, 0.68)
    ax2.set_ylim(-1.0, ymax)
    ax2.set_xlabel("Seconds after motion starts", fontsize=8.8, color="#333333")
    ax2.set_ylabel("Predicted pickoff chance (%)", fontsize=8.8, color="#333333")
    ax2.set_title("Model Pickoff Chance Across All 6 Test Clips", fontsize=9.8, color="#222222", pad=14)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=False)
    ax2.grid(axis="y", color="#eeeeee", lw=0.8)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color("#cccccc")

    fig.subplots_adjust(left=0.06, right=0.985, top=0.80, bottom=0.22, wspace=0.22)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    plt.close(fig)
    bgr = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
    if bgr.shape[1] != width or bgr.shape[0] != height:
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return bgr


def render_trend_grid_demo(
    pitcher_name: str,
    pitch_prefixes: list[str],
    pickoff_prefixes: list[str],
    tell_channel_idx: int,
    tell_title: str,
    tell_ylabel: str,
    out_video_path: Path,
    storyboard_path: Path,
    to_degrees: bool = False,
    data_dir: Path = Path("data"),
    out_fps: float = 30.0,
    slow_factor: int = 4,
    dataset_name: str = "lhp_cohort_dataset.npz",
    eval_name: str = "lhp_v2_eval.npz",
    clips_subdir: str = "lhp_clips",
    videos_subdir: str = "lhp_cohort",
    show_all_season_bg: bool = True,
) -> tuple[Path, Path]:
    """Render a plain 3-vs-3 synchronized slow-mo trend video (3 unseen pitches vs. 3 unseen pickoffs)."""
    proc = data_dir / "processed"
    ds = np.load(proc / dataset_name, allow_pickle=True)
    v2 = np.load(proc / eval_name, allow_pickle=True)
    X, y, pidx = ds["X"], ds["y"], ds["pitcher_idx"]
    t_grid = ds["t_grid"]
    fnames = [f.split("(")[0].strip() for f in ds["feature_names"]]
    pnames = list(ds["pitcher_names"])
    play_ids = list(ds["play_ids"])

    if "te_idx" in v2:
        te_idx = v2["te_idx"]
    else:
        _, te_idx = stratified_within_pitcher_split(y, pidx, test_frac=0.25, seed=42)
    beta = float(v2["beta_oof"])
    pi_te = v2["pi_te"]
    llr_te = v2["llr_te"]
    lp = np.log(np.clip(pi_te, 1e-4, 1 - 1e-4) / (1 - np.clip(pi_te, 1e-4, 1 - 1e-4)))
    probs_te = 1.0 / (1.0 + np.exp(-(lp[:, None] + beta * llr_te)))

    vid_dir = data_dir / "videos" / videos_subdir
    hl_joints = CHANNEL_JOINTS.get(fnames[tell_channel_idx], [])

    bg_pitch_vals, bg_pick_vals = None, None
    if show_all_season_bg and pitcher_name in pnames:
        pj = pnames.index(pitcher_name)
        v_all0 = X[(pidx == pj) & (y == 0), :, tell_channel_idx].copy()
        v_all1 = X[(pidx == pj) & (y == 1), :, tell_channel_idx].copy()
        bg_pitch_vals = np.degrees(v_all0) if to_degrees else v_all0
        bg_pick_vals = np.degrees(v_all1) if to_degrees else v_all1

    def _load_group(prefixes):
        caps, dfs, crops, vals, probs, priors = [], [], [], [], [], []
        for pref in prefixes:
            gi = [i for i, p in enumerate(play_ids) if pref in p][0]
            k = int(np.where(te_idx == gi)[0][0])
            vp = next(vid_dir.glob(f"*{pref}*.mp4"))
            df = add_biomechanical_features(pd.read_parquet(proc / clips_subdir / f"{play_ids[gi]}.parquet"))
            cap = cv2.VideoCapture(str(vp))
            W, H = int(cap.get(3)), int(cap.get(4))
            crops.append(_compute_crop_box(df, W, H, out_w=424, out_h=240))
            caps.append(cap)
            dfs.append(df)
            v = X[gi, :, tell_channel_idx].copy()
            vals.append(np.degrees(v) if to_degrees else v)
            probs.append(probs_te[k])
            priors.append(float(pi_te[k]))
        return caps, dfs, crops, np.array(vals), np.array(probs), np.array(priors)

    caps0, dfs0, crops0, vals0, probs0, priors0 = _load_group(pitch_prefixes)
    caps1, dfs1, crops1, vals1, probs1, priors1 = _load_group(pickoff_prefixes)

    t_timeline = np.round(np.arange(-0.24, 0.67, 1.0 / 30.0), 4)
    key_times = {0.00: None, 0.30: None, 0.60: None}

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_video_path.with_suffix(".raw.mp4")
    # 66 + 240 + 30 + 240 + 240 = 816 px height; 424*3 + 4*2 = 1280 px width
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (1280, 816))
    sep_v = np.full((240, 4, 3), 255, dtype=np.uint8)

    last_frame = None
    for t_raw in t_timeline:
        t_now = 0.0 if abs(t_raw) < 1e-4 else float(t_raw)
        h0 = _render_grid_top_header(pitcher_name, t_now, height=66)
        h1 = _render_row_label_strip("Three test pickoffs", color="#b8443a", height=30)
        row0 = np.hstack([
            _draw_grid_cell(caps0[0], dfs0[0], t_now, crops0[0], hl_joints, (156, 110, 59)),
            sep_v,
            _draw_grid_cell(caps0[1], dfs0[1], t_now, crops0[1], hl_joints, (156, 110, 59)),
            sep_v,
            _draw_grid_cell(caps0[2], dfs0[2], t_now, crops0[2], hl_joints, (156, 110, 59)),
        ])
        row1 = np.hstack([
            _draw_grid_cell(caps1[0], dfs1[0], t_now, crops1[0], hl_joints, (58, 68, 184)),
            sep_v,
            _draw_grid_cell(caps1[1], dfs1[1], t_now, crops1[1], hl_joints, (58, 68, 184)),
            sep_v,
            _draw_grid_cell(caps1[2], dfs1[2], t_now, crops1[2], hl_joints, (58, 68, 184)),
        ])
        bottom = _render_trend_strip(
            t_grid, t_now, vals0, vals1, probs0, probs1, priors0, priors1,
            tell_title=tell_title, tell_ylabel=tell_ylabel, height=240,
            bg_pitch_vals=bg_pitch_vals, bg_pick_vals=bg_pick_vals,
        )
        frame_full = np.vstack([h0, row0, h1, row1, bottom])
        for _ in range(slow_factor):
            writer.write(frame_full)
        last_frame = frame_full

        if abs(t_now - 0.33) < 0.017:
            for _ in range(int(round(out_fps * 0.6))):
                writer.write(frame_full)

        for kt in key_times:
            if key_times[kt] is None and abs(t_now - kt) < 0.018:
                key_times[kt] = frame_full.copy()

    if last_frame is not None:
        for _ in range(int(round(out_fps * 0.8))):
            writer.write(last_frame)

    writer.release()
    for c in caps0 + caps1:
        c.release()

    subprocess.run(
        [
            "/opt/homebrew/bin/ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_path),
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(out_video_path),
        ],
        check=True,
    )
    raw_path.unlink(missing_ok=True)

    frames_rgb = [cv2.cvtColor(key_times[kt], cv2.COLOR_BGR2RGB) for kt in (0.00, 0.30, 0.60) if key_times[kt] is not None]
    if frames_rgb:
        div = np.full((6, 1280, 3), 220, dtype=np.uint8)
        sheet = np.vstack([frames_rgb[0], div, frames_rgb[1], div, frames_rgb[2]])
        storyboard_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(storyboard_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    return out_video_path, storyboard_path
