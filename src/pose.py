from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from rtmlib import BodyWithFeet

# Halpe-26 keypoint names
HALPE26_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head", "neck", "hip_center",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
]

BODY_EDGES = [
    (17, 18), (18, 19),
    (18, 5), (5, 7), (7, 9),
    (18, 6), (6, 8), (8, 10),
    (19, 11), (11, 13), (13, 15),
    (19, 12), (12, 14), (14, 16),
    (5, 6), (11, 12),
]

FOOT_EDGES = [
    (15, 24), (24, 20), (15, 20), (20, 22),
    (16, 25), (25, 21), (16, 21), (21, 23),
]


class PitcherPoseExtractor:
    """Fast yolox_m pitcher acquisition + high-accuracy RTMPose-x (Halpe-26) tracking."""

    def __init__(self, device: str = "cpu", use_coreml: bool = True):
        with redirect_stdout(io.StringIO()):
            bal = BodyWithFeet(mode="balanced", backend="onnxruntime", device=device)
            perf = BodyWithFeet(mode="performance", backend="onnxruntime", device=device)
        self.det_model = bal.det_model
        self.pose_model = perf.pose_model
        if use_coreml and "CoreMLExecutionProvider" in ort.get_available_providers():
            self.pose_model.session = ort.InferenceSession(
                self.pose_model.onnx_model,
                providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
            )

    def _find_pitcher_bbox(self, frame: np.ndarray, prev_center=None) -> np.ndarray | None:
        H, W = frame.shape[:2]
        bboxes = self.det_model(frame)
        # Reject closeup shots (batter/pitcher face closeup has a giant foreground box)
        if any((b[3] - b[1]) / H > 0.65 for b in bboxes):
            return None
        candidates = []
        for b in bboxes:
            x1, y1, x2, y2 = b[:4]
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            cx, cy = 0.5 * (x1 + x2) / W, 0.5 * (y1 + y2) / H
            # Center-field pitcher on mound: full-screen height (rejects PiP & closeups), centered
            if 0.28 <= bh <= 0.58 and bw <= 0.35 and 0.30 <= cx <= 0.70 and 0.42 <= cy <= 0.85:
                if prev_center is not None:
                    dist = np.hypot(cx - prev_center[0], cy - prev_center[1])
                    if dist > 0.12:
                        continue
                    score = -dist
                else:
                    # Prefer taller, closer-to-center person (pitcher is foreground of catcher/ump/batter)
                    score = bh - 0.5 * abs(cx - 0.50)
                candidates.append((score, b[:4].astype(float)))
        if not candidates:
            return None
        candidates.sort(key=lambda x: -x[0])
        return candidates[0][1]

    @staticmethod
    def _bbox_from_kpts(kpts: np.ndarray, W: int, H: int, pad: float = 0.30) -> np.ndarray:
        x1, y1 = kpts[:, 0].min(), kpts[:, 1].min()
        x2, y2 = kpts[:, 0].max(), kpts[:, 1].max()
        bw, bh = max(x2 - x1, 40.0), max(y2 - y1, 80.0)
        return np.array([
            max(0.0, x1 - pad * bw),
            max(0.0, y1 - pad * bh),
            min(float(W), x2 + pad * bw),
            min(float(H), y2 + pad * bh),
        ])

    @staticmethod
    def _detect_shot_boundaries(video_path: Path, step: int = 2) -> tuple[list[tuple[int, int]], float, int, int]:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        prev_hist = None
        cuts = [0]
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                small = cv2.resize(frame, (160, 90))
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                if prev_hist is not None:
                    corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                    if corr < 0.78 and (idx - cuts[-1]) >= int(0.4 * fps):
                        cuts.append(idx)
                prev_hist = hist
            idx += 1
        cap.release()
        cuts.append(n_frames)
        shots = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
        return shots, fps, W, H

    def _select_mound_shot(self, video_path: Path, shots: list[tuple[int, int]]) -> tuple[int, int] | None:
        cap = cv2.VideoCapture(str(video_path))
        for s, e in shots:
            length = e - s
            if length < 20:
                continue
            probe_idx = s + min(15, length // 3)
            cap.set(cv2.CAP_PROP_POS_FRAMES, probe_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            bbox = self._find_pitcher_bbox(frame)
            if bbox is not None:
                cap.release()
                return (s, e)
        cap.release()
        return None

    def extract_clip(
        self,
        video_path: Path,
        cache_path: Path | None = None,
        stride: int = 2,
    ) -> pd.DataFrame:
        """Extract pitcher Halpe-26 keypoints across the center-field camera shot."""
        if cache_path is not None and cache_path.exists():
            return add_biomechanical_features(pd.read_parquet(cache_path))

        shots, fps, W, H = self._detect_shot_boundaries(video_path, step=stride)
        selected = self._select_mound_shot(video_path, shots)
        if selected is None:
            return pd.DataFrame()
        shot_start, shot_end = selected

        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, shot_start)

        rows = []
        bbox = None
        anchor_center = None
        prev_gray = None
        frames_since_det = 0

        # Skip frames after ~1.3s of post-motion follow-through (no need to pose-track post-play walking)
        motion_started_frame = None
        for fidx in range(shot_start, shot_end):
            ok, frame = cap.read()
            if not ok:
                break
            if (fidx - shot_start) % stride != 0:
                continue

            # Detect strong camera pan (e.g., broadcast panning from mound to 1B on a pickoff)
            gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
            if prev_gray is not None and len(rows) > 10:
                # Check background shift in top half (stands/wall) via phase correlation
                shift, resp = cv2.phaseCorrelate(
                    prev_gray[:45].astype(np.float32),
                    gray[:45].astype(np.float32),
                )
                if np.hypot(shift[0], shift[1]) > 4.0:
                    break
            prev_gray = gray

            if bbox is None:
                det_box = self._find_pitcher_bbox(frame, prev_center=anchor_center)
                if det_box is not None:
                    bbox = det_box
                else:
                    continue

            kpts_all, scores_all = self.pose_model(frame, bboxes=[bbox])
            kpts, sc = kpts_all[0], scores_all[0]

            cx = float(kpts[19, 0]) / W
            cy = float(kpts[19, 1]) / H
            if anchor_center is None:
                anchor_center = (cx, cy)
            elif np.hypot(cx - anchor_center[0], cy - anchor_center[1]) > 0.16:
                break

            # Update tracking bbox from keypoints for next frame
            bbox = self._bbox_from_kpts(kpts, W, H, pad=0.30)

            rec = {
                "frame_idx": fidx,
                "time_sec": fidx / fps,
                "fps": fps,
                "width": W,
                "height": H,
                "bbox_x1": float(bbox[0]),
                "bbox_y1": float(bbox[1]),
                "bbox_x2": float(bbox[2]),
                "bbox_y2": float(bbox[3]),
            }
            for j, name in enumerate(HALPE26_NAMES):
                rec[f"{name}_x"] = float(kpts[j, 0])
                rec[f"{name}_y"] = float(kpts[j, 1])
                rec[f"{name}_conf"] = float(sc[j])
            rows.append(rec)

        cap.release()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df = add_biomechanical_features(df)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_path, index=False)
        return df


def _foot_angle_deg(heel_x, heel_y, toe_x, toe_y, b_start: int = 0, b_end: int = 10) -> np.ndarray:
    """Unwrapped heel-to-big-toe angle change (degrees relative to quiet set window)."""
    rad = np.unwrap(np.arctan2(toe_y - heel_y, toe_x - heel_x))
    deg = np.degrees(rad)
    return deg - np.median(deg[b_start:b_end])


def add_biomechanical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute torso-normalized positions, foot angles, and backward-anchored lower-body onset t=0."""
    if df.empty:
        return df
    df = df.copy()

    # Scale = median torso length (neck to hip_center)
    torso = np.hypot(
        df["neck_x"] - df["hip_center_x"],
        df["neck_y"] - df["hip_center_y"],
    )
    scale = float(np.median(torso)) if np.median(torso) > 1.0 else 1.0

    # Lower-body motion speed (ignores glove/wrist fidgeting, PitchCom, and coming-set hand motion)
    lb_joints = ["left_knee", "right_knee", "left_ankle", "right_ankle", "hip_center"]
    vel = np.zeros(len(df))
    dt = np.gradient(df["time_sec"].values)
    dt = np.where(dt > 0, dt, 1.0 / 30.0)
    for j in lb_joints:
        vx = np.gradient(df[f"{j}_x"].values) / (scale * dt)
        vy = np.gradient(df[f"{j}_y"].values) / (scale * dt)
        vel += np.hypot(vx, vy)
    lb_spd = pd.Series(vel / len(lb_joints)).rolling(5, center=True, min_periods=1).mean().to_numpy()
    df["motion_speed"] = lb_spd

    # Find first major lower-body burst and walk backward into the quiet pre-delivery set plateau
    peak_val = float(np.max(lb_spd))
    burst_thresh = max(0.85, 0.50 * peak_val)
    burst_idxs = np.where(lb_spd >= burst_thresh)[0]
    if len(burst_idxs) == 0:
        t0_idx = 0
    else:
        first_burst = int(burst_idxs[0])
        pre = lb_spd[:max(first_burst, 1)]
        quiet = float(np.percentile(pre, 25)) if len(pre) >= 4 else float(np.min(pre))
        onset_thresh = quiet + max(0.22, 0.10 * (peak_val - quiet))
        t0_idx = first_burst
        while t0_idx > 0 and lb_spd[t0_idx] > onset_thresh:
            t0_idx -= 1

    df["t_aligned"] = df["time_sec"] - float(df.loc[t0_idx, "time_sec"])

    # Anchor all set-position baselines to the quiet frames immediately preceding t0_idx
    b_start = max(0, t0_idx - 10)
    b_end = max(b_start + 1, t0_idx + 1)
    for side in ("left", "right"):
        # Upward lift is positive (-y in image coords)
        knee_y_norm = -(df[f"{side}_knee_y"] - df["hip_center_y"]) / scale
        ankle_y_norm = -(df[f"{side}_ankle_y"] - df["hip_center_y"]) / scale
        ankle_x_norm = (df[f"{side}_ankle_x"] - df["hip_center_x"]) / scale
        df[f"{side}_knee_lift"] = knee_y_norm - knee_y_norm.iloc[b_start:b_end].median()
        df[f"{side}_ankle_lift"] = ankle_y_norm - ankle_y_norm.iloc[b_start:b_end].median()
        df[f"{side}_ankle_dx"] = ankle_x_norm - ankle_x_norm.iloc[b_start:b_end].median()
        df[f"{side}_foot_angle"] = _foot_angle_deg(
            df[f"{side}_heel_x"].to_numpy(), df[f"{side}_heel_y"].to_numpy(),
            df[f"{side}_big_toe_x"].to_numpy(), df[f"{side}_big_toe_y"].to_numpy(),
            b_start=b_start, b_end=b_end,
        )

    # Shoulder & hip apparent horizontal width (relative to quiet set baseline -> tracks torso rotation)
    sh_dx = (df["left_shoulder_x"] - df["right_shoulder_x"]) / scale
    hip_dx = (df["left_hip_x"] - df["right_hip_x"]) / scale
    df["shoulder_dx"] = sh_dx - sh_dx.iloc[b_start:b_end].median()
    df["hip_dx"] = hip_dx - hip_dx.iloc[b_start:b_end].median()
    df["hip_x_shift"] = (df["hip_center_x"] - df["hip_center_x"].iloc[b_start:b_end].median()) / scale
    return df


def render_skeleton_video(
    video_path: Path,
    pose_df: pd.DataFrame,
    out_path: Path,
    conf_thresh: float = 0.35,
) -> Path:
    """Render an H.264 MP4 overlay of Halpe-26 body + foot skeleton on the tracked frames."""
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".raw.mp4")

    cap = cv2.VideoCapture(str(video_path))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(pose_df["fps"].iloc[0])
    stride = int(round(pose_df["frame_idx"].diff().median())) if len(pose_df) > 1 else 1
    out_fps = fps / max(stride, 1)

    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))

    for _, row in pose_df.iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_idx"]))
        ok, frame = cap.read()
        if not ok:
            continue

        pts = [(int(row[f"{n}_x"]), int(row[f"{n}_y"])) for n in HALPE26_NAMES]
        confs = [float(row[f"{n}_conf"]) for n in HALPE26_NAMES]

        # Body edges (cyan)
        for a, b in BODY_EDGES:
            if confs[a] >= conf_thresh and confs[b] >= conf_thresh:
                cv2.line(frame, pts[a], pts[b], (255, 220, 0), 2, cv2.LINE_AA)

        # Foot edges (bright magenta/orange so heel->toe angle stands out)
        for a, b in FOOT_EDGES:
            if confs[a] >= conf_thresh and confs[b] >= conf_thresh:
                cv2.line(frame, pts[a], pts[b], (0, 120, 255), 3, cv2.LINE_AA)

        # Keypoint dots
        for j, (pt, c) in enumerate(zip(pts, confs)):
            if c >= conf_thresh:
                color = (0, 120, 255) if j >= 20 else (0, 255, 120)
                cv2.circle(frame, pt, 3 if j < 20 else 4, color, -1, cv2.LINE_AA)

        # Minimal timestamp badge
        cv2.putText(
            frame,
            f"t = {row['t_aligned']:+.2f}s | L_foot={row['left_foot_angle']:+.0f} deg | R_foot={row['right_foot_angle']:+.0f} deg",
            (20, H - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

    cap.release()
    writer.release()

    # Re-encode to browser/Jupyter-playable H.264
    ffmpeg_bin = "/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else "ffmpeg"
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-i", str(tmp_path),
            "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_path),
        ],
        check=True,
    )
    tmp_path.unlink(missing_ok=True)
    return out_path


def _draw_callout_pill(
    img: np.ndarray,
    target_pt: tuple[int, int],
    box_x: int,
    box_y: int,
    text: str,
    accent_bgr: tuple[int, int, int],
) -> None:
    """Draw a crisp translucent measurement pill with a leader line pointing to target_pt."""
    H, W = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.48, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    pad_x, pad_y = 8, 6
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y

    x0 = int(np.clip(box_x, 8, W - bw - 8))
    y0 = int(np.clip(box_y - bh // 2, 12, H - bh - 8))
    x1, y1 = x0 + bw, y0 + bh

    # Leader line from nearest horizontal edge of the pill to the joint
    lx = x1 if target_pt[0] > (x0 + x1) // 2 else x0
    ly = (y0 + y1) // 2
    cv2.line(img, (lx, ly), target_pt, accent_bgr, 2, cv2.LINE_AA)
    cv2.circle(img, target_pt, 5, accent_bgr, -1, cv2.LINE_AA)
    cv2.circle(img, target_pt, 6, (255, 255, 255), 1, cv2.LINE_AA)

    # Dark translucent pill with colored left stripe
    roi = img[y0:y1, x0:x1]
    bg = np.full_like(roi, (18, 22, 30))
    img[y0:y1, x0:x1] = cv2.addWeighted(bg, 0.80, roi, 0.20, 0)
    cv2.rectangle(img, (x0, y0), (x1, y1), accent_bgr, 1, cv2.LINE_AA)
    cv2.rectangle(img, (x0, y0), (x0 + 4, y1), accent_bgr, -1)
    cv2.putText(img, text, (x0 + pad_x + 2, y1 - pad_y), font, scale, (248, 248, 248), thick, cv2.LINE_AA)


def _compute_tight_crop(pose_df: pd.DataFrame, W: int, H: int, out_w: int = 640, out_h: int = 380) -> tuple[int, int, int, int]:
    """Compute a stable zoomed bounding box centered on the pitcher with room for side callouts."""
    sub = pose_df[pose_df["t_aligned"].between(-0.4, 1.2)]
    if len(sub) < 5:
        sub = pose_df
    torso = float(np.hypot(sub["neck_x"] - sub["hip_center_x"], sub["neck_y"] - sub["hip_center_y"]).median())
    crop_h = int(np.clip(round(torso * 4.4), 310, min(H, 500)))
    crop_w = min(W, int(round(crop_h * (out_w / out_h))))

    cx = float(sub["hip_center_x"].median())
    cy = float(sub["hip_center_y"].median() + 0.14 * torso)
    x0 = int(np.clip(round(cx - crop_w / 2), 0, W - crop_w))
    y0 = int(np.clip(round(cy - crop_h / 2), 0, H - crop_h))
    return x0, y0, x0 + crop_w, y0 + crop_h


def _draw_annotated_pitcher_pane(
    cap: cv2.VideoCapture,
    pose_df: pd.DataFrame,
    t_now: float,
    crop_box: tuple[int, int, int, int],
    lead_side: str,
    back_side: str,
    title: str,
    accent_bgr: tuple[int, int, int],
    out_w: int = 640,
    out_h: int = 380,
    conf_thresh: float = 0.30,
) -> np.ndarray:
    """Render one zoomed pitcher pane with skeleton + all 4 live measurements drawn by their joints."""
    t_arr = pose_df["t_aligned"].to_numpy()
    panned = bool(t_now > float(t_arr[-1]) + 0.02)
    idx = len(pose_df) - 1 if panned else int(np.argmin(np.abs(t_arr - t_now)))
    row = pose_df.iloc[idx]

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_idx"]))
    ok, frame = cap.read()
    if not ok:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    x0, y0, x1, y1 = crop_box
    sx = out_w / (x1 - x0)
    sy = out_h / (y1 - y0)
    pane = cv2.resize(frame[y0:y1, x0:x1], (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    pts = {
        n: (int(round((row[f"{n}_x"] - x0) * sx)), int(round((row[f"{n}_y"] - y0) * sy)))
        for n in HALPE26_NAMES
    }
    confs = {n: float(row[f"{n}_conf"]) for n in HALPE26_NAMES}

    # Base skeleton
    for a, b in BODY_EDGES:
        na, nb = HALPE26_NAMES[a], HALPE26_NAMES[b]
        if confs[na] >= conf_thresh and confs[nb] >= conf_thresh:
            cv2.line(pane, pts[na], pts[nb], (230, 220, 185), 2, cv2.LINE_AA)
    for a, b in FOOT_EDGES:
        na, nb = HALPE26_NAMES[a], HALPE26_NAMES[b]
        if confs[na] >= conf_thresh and confs[nb] >= conf_thresh:
            cv2.line(pane, pts[na], pts[nb], (180, 200, 220), 2, cv2.LINE_AA)

    # Highlight the 4 measured structures directly on the body
    hip_l, hip_r = pts["left_hip"], pts["right_hip"]
    hip_mid = ((hip_l[0] + hip_r[0]) // 2, (hip_l[1] + hip_r[1]) // 2)
    cv2.line(pane, hip_l, hip_r, (90, 230, 120), 4, cv2.LINE_AA)  # Hip Width Δx (green)

    lead_knee_pt = pts[f"{lead_side}_knee"]
    lead_hip_pt = pts[f"{lead_side}_hip"]
    # Vertical knee-height reference line from hip level to lead knee (cyan-gold)
    cv2.line(pane, (lead_knee_pt[0], lead_hip_pt[1]), lead_knee_pt, (255, 215, 70), 3, cv2.LINE_AA)

    # Heel -> big toe angle arrows for lead foot (orange) and back foot (magenta)
    l_heel, l_toe = pts[f"{lead_side}_heel"], pts[f"{lead_side}_big_toe"]
    b_heel, b_toe = pts[f"{back_side}_heel"], pts[f"{back_side}_big_toe"]
    cv2.arrowedLine(pane, l_heel, l_toe, (40, 155, 255), 3, cv2.LINE_AA, tipLength=0.35)
    cv2.arrowedLine(pane, b_heel, b_toe, (235, 110, 235), 3, cv2.LINE_AA, tipLength=0.35)
    l_foot_mid = ((l_heel[0] + l_toe[0]) // 2, (l_heel[1] + l_toe[1]) // 2)
    b_foot_mid = ((b_heel[0] + b_toe[0]) // 2, (b_heel[1] + b_toe[1]) // 2)

    # Live numeric values
    val_knee = float(row[f"{lead_side}_knee_lift"])
    val_hip = float(row["hip_dx"])
    val_lf = float(row[f"{lead_side}_foot_angle"])
    val_bf = float(row[f"{back_side}_foot_angle"])

    # Place 4 clean non-overlapping callout pills (left column: lead knee & lead foot; right column: hip & back foot)
    cx = pts["hip_center"][0]
    left_x = max(12, cx - 235)
    right_x = min(out_w - 172, cx + 82)

    y_lk = int(np.clip(lead_knee_pt[1] - 18, 24, out_h - 90))
    y_lf = int(np.clip(l_foot_mid[1] + 6, y_lk + 42, out_h - 24))
    y_hip = int(np.clip(hip_mid[1] - 26, 24, out_h - 90))
    y_bf = int(np.clip(b_foot_mid[1] + 6, y_hip + 42, out_h - 24))

    _draw_callout_pill(pane, lead_knee_pt, left_x, y_lk, f"Knee Lift: {val_knee:+.2f}", (255, 215, 70))
    _draw_callout_pill(pane, l_foot_mid, left_x, y_lf, f"Lead Foot: {val_lf:+.0f} deg", (40, 155, 255))
    _draw_callout_pill(pane, hip_mid, right_x, y_hip, f"Hip dx: {val_hip:+.2f}", (90, 230, 120))
    _draw_callout_pill(pane, b_foot_mid, right_x, y_bf, f"Back Foot: {val_bf:+.0f} deg", (235, 110, 235))
    return pane


def render_measurement_slomo_video(
    pitch_video: Path,
    pitch_df: pd.DataFrame,
    po_video: Path,
    po_df: pd.DataFrame,
    out_path: Path,
    title: str,
    lead_side: str,
    back_side: str,
    speed: float = 0.25,
    t_min: float = -0.35,
    t_max: float = 1.15,
    overwrite: bool = False,
    snapshot_path: Path | None = None,
) -> Path:
    """Render side-by-side slow-motion video with on-body measurement callouts and progressive dot-drawn plots."""
    if not overwrite and out_path.exists() and out_path.stat().st_size > 0 and (snapshot_path is None or snapshot_path.exists()):
        return out_path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = pitch_df[(pitch_df["t_aligned"] >= t_min - 0.05) & (pitch_df["t_aligned"] <= t_max + 0.05)].reset_index(drop=True)
    q = po_df[(po_df["t_aligned"] >= t_min - 0.05) & (po_df["t_aligned"] <= t_max + 0.05)].reset_index(drop=True)

    signals = [
        (f"{lead_side}_knee_lift", f"Lead ({lead_side[0].upper()}) Knee Lift"),
        ("hip_dx", "Hip Width Δx"),
        (f"{lead_side}_foot_angle", f"Lead ({lead_side[0].upper()}) Foot (deg)"),
        (f"{back_side}_foot_angle", f"Back ({back_side[0].upper()}) Foot (deg)"),
    ]

    # Precompute fixed y-limits so the 4 plots never rescale while the dots draw
    ylims = []
    for col, _ in signals:
        vals = np.concatenate([p[col].to_numpy(), q[col].to_numpy()])
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        pad = max(0.08 * (hi - lo), 0.05 if hi - lo < 5 else 10.0)
        ylims.append((lo - pad, hi + pad))

    cap_p = cv2.VideoCapture(str(pitch_video))
    cap_q = cv2.VideoCapture(str(po_video))
    crop_p = _compute_tight_crop(p, int(cap_p.get(3)), int(cap_p.get(4)))
    crop_q = _compute_tight_crop(q, int(cap_q.get(3)), int(cap_q.get(4)))

    dt_step = 1.0 / 30.0
    t_end = min(t_max, float(p["t_aligned"].max()))
    t_timeline = np.round(np.arange(max(t_min, float(p["t_aligned"].min())), t_end + 1e-4, dt_step), 4)
    repeat_n = max(1, int(round(1.0 / speed)))
    out_fps = 30.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".raw.mp4")
    W_out, H_top, H_bot = 1280, 380, 380
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W_out, H_top + H_bot))

    pt_arr = p["t_aligned"].to_numpy()
    qt_arr = q["t_aligned"].to_numpy()
    q_max_t = float(qt_arr[-1])

    snap_frame = None
    last_frame = None
    dpi = 100
    for t_raw in t_timeline:
        t_now = 0.0 if abs(t_raw) < 1e-4 else float(t_raw)

        pane_p = _draw_annotated_pitcher_pane(
            cap_p, p, t_now, crop_p, lead_side, back_side,
            title=f"{title.split(':')[0]} — PITCH",
            accent_bgr=(143, 92, 43),   # #2b5c8f in BGR
        )
        pane_q = _draw_annotated_pitcher_pane(
            cap_q, q, t_now, crop_q, lead_side, back_side,
            title=f"{title.split(':')[0]} — PICKOFF 1B",
            accent_bgr=(82, 78, 196),   # #c44e52 in BGR
        )
        top = np.hstack([pane_p, pane_q])
        cv2.line(top, (640, 0), (640, H_top), (235, 235, 235), 2)

        # Render 2x2 progressive plots (lines are invisible ahead of the moving dots!)
        fig, axes = plt.subplots(2, 2, figsize=(W_out / dpi, H_bot / dpi), dpi=dpi, sharex=True)
        fig.patch.set_facecolor("#f8f9fa")
        for ax, (col, ylabel), (ylo, yhi) in zip(axes.flat, signals, ylims):
            ax.set_facecolor("#ffffff")
            ax.axvline(0.0, color="#555555", ls="--", lw=1.0, alpha=0.6)
            ax.axvline(t_now, color="#111111", ls=":", lw=1.0, alpha=0.55)

            # Pitch progressive line + moving dot
            p_vals = p[col].to_numpy()
            pm = pt_arr <= t_now + 1e-6
            yp_now = float(np.interp(t_now, pt_arr, p_vals))
            tp_draw = np.append(pt_arr[pm], t_now)
            yp_draw = np.append(p_vals[pm], yp_now)
            ax.plot(tp_draw, yp_draw, color="#2b5c8f", lw=2.3, label="Pitch")
            ax.scatter([t_now], [yp_now], color="#2b5c8f", s=56, zorder=5, edgecolor="white", lw=1.3)

            # Pickoff progressive line + moving dot (freezes at q_max_t after camera pans)
            q_vals = q[col].to_numpy()
            tq_eff = min(t_now, q_max_t)
            qm = qt_arr <= tq_eff + 1e-6
            yq_now = float(np.interp(tq_eff, qt_arr, q_vals))
            tq_draw = np.append(qt_arr[qm], tq_eff)
            yq_draw = np.append(q_vals[qm], yq_now)
            ax.plot(tq_draw, yq_draw, color="#c44e52", lw=2.3, label="Pickoff 1B")
            ax.scatter([tq_eff], [yq_now], color="#c44e52", s=56, zorder=5, edgecolor="white", lw=1.3)

            ax.set_xlim(t_min, t_end + 0.03)
            ax.set_ylim(ylo, yhi)
            ax.set_ylabel(ylabel, fontsize=8.8)
            ax.grid(True, alpha=0.28)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        axes[0, 0].legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)
        axes[1, 0].set_xlabel("Time from First Motion (s)", fontsize=9.2)
        axes[1, 1].set_xlabel("Time from First Motion (s)", fontsize=9.2)
        fig.subplots_adjust(left=0.065, right=0.985, top=0.95, bottom=0.13, wspace=0.16, hspace=0.20)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        plt.close(fig)
        bot = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
        if bot.shape[1] != W_out or bot.shape[0] != H_bot:
            bot = cv2.resize(bot, (W_out, H_bot), interpolation=cv2.INTER_AREA)

        frame_full = np.vstack([top, bot])
        for _ in range(repeat_n):
            writer.write(frame_full)
        last_frame = frame_full
        if snap_frame is None and abs(t_now - 0.35) < 0.02:
            snap_frame = frame_full.copy()

    # Hold final frame 1 second so the completed curves stay visible
    if last_frame is not None:
        for _ in range(int(round(out_fps * 1.0))):
            writer.write(last_frame)

    writer.release()
    cap_p.release()
    cap_q.release()

    ffmpeg_bin = "/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else "ffmpeg"
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-i", str(tmp_path),
            "-vcodec", "libx264", "-profile:v", "main", "-level", "3.1",
            "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
            str(out_path),
        ],
        check=True,
    )
    tmp_path.unlink(missing_ok=True)

    if snapshot_path is not None and snap_frame is not None:
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(snapshot_path), snap_frame)

    return out_path
