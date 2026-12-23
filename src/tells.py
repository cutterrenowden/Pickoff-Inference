import logging
from pathlib import Path
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from src.model import evaluate_sequential_metrics
from src.pose import add_biomechanical_features


def extract_premotion_features(
    play_ids: list[str] | np.ndarray,
    pitcher_idx: np.ndarray,
    y: np.ndarray,
    pitcher_names: list[str],
    clips_dir: Path,
) -> pd.DataFrame:
    """Extract trim-invariant pre-motion (t <= 0) tempo, glove-shift, and head-look features."""
    rows = []
    for i, pid_str in enumerate(play_ids):
        df = add_biomechanical_features(pd.read_parquet(clips_dir / f"{pid_str}.parquet"))
        pre = df[df["t_aligned"] <= 0.0].copy()
        pre_dur = float(-pre["t_aligned"].min())
        torso = float(np.hypot(df["neck_x"] - df["hip_center_x"], df["neck_y"] - df["hip_center_y"]).median())
        if len(pre) < 6 or torso <= 1.0:
            continue

        # Check whether quiet set hold is left-censored by clip start
        dt = np.gradient(pre["time_sec"].values)
        dt = np.where(dt > 0, dt, 1.0 / 30.0)
        w_vel = np.zeros(len(pre))
        for j in ["left_wrist", "right_wrist", "left_knee", "right_knee", "hip_center"]:
            vx = np.gradient(pre[f"{j}_x"].values) / (torso * dt)
            vy = np.gradient(pre[f"{j}_y"].values) / (torso * dt)
            w_vel += np.hypot(vx, vy)
        w_spd = pd.Series(w_vel / 5.0).rolling(5, center=True, min_periods=1).mean().to_numpy()
        k = len(pre) - 2
        while k > 0 and w_spd[k] < 0.45:
            k -= 1
        quiet_hold_s = float(pre["t_aligned"].iloc[-1] - pre["t_aligned"].iloc[k])
        censored_hold = bool(k == 0)

        t_pre = pre["t_aligned"].to_numpy()
        mid_ear_x = 0.5 * (pre["left_ear_x"] + pre["right_ear_x"])
        hy = pd.Series((pre["nose_x"] - mid_ear_x) / torso).rolling(3, center=True, min_periods=1).mean().to_numpy()

        # Trim-invariant features computed strictly on fixed [-0.80, 0.0]s or per-second rates
        win = t_pre >= -0.80
        hy_win = hy[win] if win.sum() >= 4 else hy
        dur_win = float(t_pre[-1] - t_pre[win][0]) if win.sum() >= 4 else max(pre_dur, 0.2)
        hy_travel = float(np.sum(np.abs(np.diff(hy_win))) / max(dur_win, 0.2))
        hy_range = float(np.percentile(hy_win, 95) - np.percentile(hy_win, 5))

        m_last = t_pre >= -0.25
        m_prev = (t_pre >= -0.60) & (t_pre < -0.25)
        hy_last = float(hy[m_last].mean()) if m_last.any() else float(hy[-1])
        hy_prev = float(hy[m_prev].mean()) if m_prev.any() else hy_last
        hy_shift_pre = hy_last - hy_prev

        hands_y = -(0.5 * (pre["left_wrist_y"] + pre["right_wrist_y"]) - pre["hip_center_y"]) / torso
        g_last = float(hands_y[m_last].mean()) if m_last.any() else float(hands_y.iloc[-1])
        g_prev = float(hands_y[m_prev].mean()) if m_prev.any() else g_last
        glove_shift_pre = g_last - g_prev

        rows.append({
            "play_id": pid_str,
            "pitcher_idx": int(pitcher_idx[i]),
            "pitcher_name": pitcher_names[int(pitcher_idx[i])],
            "y": int(y[i]),
            "pre_dur": pre_dur,
            "quiet_hold_s": quiet_hold_s,
            "censored_hold": censored_hold,
            "glove_shift_pre": glove_shift_pre,
            "hy_travel": hy_travel,
            "hy_range": hy_range,
            "hy_shift_pre": hy_shift_pre,
        })
    return pd.DataFrame(rows)


def compute_earliest_credible_tells(
    idata: az.InferenceData,
    Phi: np.ndarray,
    t_grid: np.ndarray,
    pitcher_names: list[str],
    feature_names: list[str],
    t_max: float = 0.35,
    prob_thresh: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Find earliest t <= t_max where posterior P(delta_{j,d}(t) != 0) >= prob_thresh.

    Returns (earliest_t_df, signed_delta_df, delta_curves_draws).
    """
    d_s = idata.posterior["delta"].stack(s=("chain", "draw")).transpose("s", "pitcher", "feature", "basis").values
    delta_curves = np.einsum("tk,sjdk->sjtd", Phi, d_s)  # (S, J, T, D)

    early_idx = np.where((t_grid >= 0.05) & (t_grid <= t_max))[0]
    J, D = len(pitcher_names), len(feature_names)
    t_first = np.full((J, D), np.nan)
    val_at_first = np.full((J, D), np.nan)

    for j in range(J):
        for d in range(D):
            sub = delta_curves[:, j, early_idx, d]  # (S, Te)
            p_pos = (sub > 0).mean(axis=0)
            cert = np.maximum(p_pos, 1.0 - p_pos)
            hits = np.where(cert >= prob_thresh)[0]
            if len(hits) > 0:
                hi = int(hits[0])
                t_first[j, d] = float(t_grid[early_idx[hi]])
                val_at_first[j, d] = float(sub[:, hi].mean())

    t_df = pd.DataFrame(t_first, index=pitcher_names, columns=feature_names)
    v_df = pd.DataFrame(val_at_first, index=pitcher_names, columns=feature_names)
    return t_df, v_df, delta_curves


def single_channel_early_auc(
    X_te: np.ndarray,
    j_te: np.ndarray,
    y_te: np.ndarray,
    idata_3lvl: az.InferenceData,
    Phi: np.ndarray,
    t_grid: np.ndarray,
    feature_names: list[str],
    max_draws: int = 250,
) -> pd.DataFrame:
    """Compute strictly-causal single-channel held-out ROC-AUC across t_grid (channel importance)."""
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
    N, T, D = X_te.shape
    dist_mat = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    Phi_gram = Phi @ Phi.T
    eye = np.eye(T) * 1e-5
    c_half = -0.5 * np.log(2.0 * np.pi)

    auc_mat = np.zeros((D, T))
    for d in range(D):
        # Precompute Cholesky factors for channel d across S draws
        Ls = []
        log_diags = []
        for s in range(S):
            ar_var = (sig_all[s, d] ** 2) / (1.0 - rho_all[s, d] ** 2)
            cov = (gam_all[s, d] ** 2) * Phi_gram + ar_var * (rho_all[s, d] ** dist_mat) + eye
            L = np.linalg.cholesky(cov)
            Ls.append(L)
            log_diags.append(np.log(np.diag(L)))

        probs_d = np.zeros((N, T))
        for n in range(N):
            j = int(j_te[n])
            mu0 = np.einsum("tk,sk->st", Phi, w_all[:, j, d, :])
            mu1 = np.einsum("tk,sk->st", Phi, w_all[:, j, d, :] + d_all[:, j, d, :])
            cll0 = np.empty((S, T))
            cll1 = np.empty((S, T))
            for s in range(S):
                z0 = solve_triangular(Ls[s], X_te[n, :, d] - mu0[s], lower=True)
                z1 = solve_triangular(Ls[s], X_te[n, :, d] - mu1[s], lower=True)
                cll0[s] = np.cumsum(c_half - log_diags[s] - 0.5 * z0 ** 2)
                cll1[s] = np.cumsum(c_half - log_diags[s] - 0.5 * z1 ** 2)
            lp0 = logsumexp(cll0, axis=0) - np.log(S)
            lp1 = logsumexp(cll1, axis=0) - np.log(S)
            probs_d[n] = 1.0 / (1.0 + np.exp(-(lp1 - lp0)))

        m = evaluate_sequential_metrics(probs_d, y_te, t_grid)
        auc_mat[d] = m["roc_auc"].to_numpy()

    return pd.DataFrame(auc_mat.T, index=np.round(t_grid, 3), columns=feature_names)


def fit_or_load_premotion_hierarchical(
    pre_df: pd.DataFrame,
    feature_cols: list[str],
    n_pitchers: int,
    cache_path: Path | None = None,
    draws: int = 800,
    tune: int = 800,
    chains: int = 4,
    seed: int = 42,
) -> az.InferenceData:
    """Hierarchical Bayesian random-slopes test of pre-motion tells (within-pitcher standardized)."""
    if cache_path is not None and cache_path.exists():
        return az.from_netcdf(cache_path)

    logging.getLogger("pymc").setLevel(logging.ERROR)
    # Within-pitcher demean & globally standardize each pre-motion feature
    Z = np.zeros((len(pre_df), len(feature_cols)), dtype=float)
    for f, col in enumerate(feature_cols):
        dm = pre_df[col] - pre_df.groupby("pitcher_idx")[col].transform("mean")
        sd = float(dm.std())
        Z[:, f] = (dm / (sd if sd > 1e-6 else 1.0)).to_numpy()

    j_obs = pre_df["pitcher_idx"].to_numpy(dtype=int)
    y_obs = pre_df["y"].to_numpy(dtype=int)
    F = len(feature_cols)

    coords = {"pitcher": np.arange(n_pitchers), "pre_feat": feature_cols}
    with pm.Model(coords=coords) as model:
        a_j = pm.Normal("a_j", mu=-0.5, sigma=1.0, dims="pitcher")
        mu_b = pm.Normal("mu_b", mu=0.0, sigma=0.7, dims="pre_feat")
        sigma_b = pm.HalfNormal("sigma_b", sigma=0.5, dims="pre_feat")
        z_b = pm.Normal("z_b", mu=0.0, sigma=1.0, dims=("pitcher", "pre_feat"))
        beta = pm.Deterministic("beta", mu_b[None, :] + sigma_b[None, :] * z_b, dims=("pitcher", "pre_feat"))

        logit_p = a_j[j_obs] + pm.math.sum(beta[j_obs] * Z, axis=1)
        pm.Bernoulli("obs", logit_p=logit_p, observed=y_obs)
        idata = pm.sample(
            draws=draws, tune=tune, chains=chains,
            target_accept=0.92, random_seed=seed, progressbar=False,
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        idata.to_netcdf(cache_path)
    return idata
