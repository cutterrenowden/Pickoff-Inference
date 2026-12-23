"""Fit the full 7-channel (with Head Turn dx) hierarchical Bayesian pipeline on the 2026 30-LHP dataset."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import arviz as az
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from src.model import (
    adapt_new_pitcher_probs,
    evaluate_sequential_metrics,
    fit_or_load_model,
    make_bspline_basis,
    standardize_trajectories,
    stratified_within_pitcher_split,
)
from src.model_v2 import (
    FOOT_IDX,
    combine_prior_and_llr,
    fit_or_load_context_prior,
    fit_or_load_kronecker_model,
    fit_safebayes_beta,
    get_body_idx,
    predict_context_priors,
    sequential_llr_kronecker,
    weighted_calibration_metrics,
)
from src.tells import (
    extract_premotion_features,
    fit_or_load_premotion_hierarchical,
)


def build_7ch_dataset(proc: Path) -> Path:
    """Append zero-anchored Head Turn dx (nose_x - mid_ear_x)/torso as channel 6."""
    out_path = proc / "lhp_2026_dataset_7ch.npz"
    if out_path.exists():
        d = np.load(out_path, allow_pickle=True)
        print(f"[1/6] Using existing 7-channel 2026 dataset: X={d['X'].shape}, pitchers={len(d['pitcher_names'])}, pickoffs={int(d['y'].sum())}", flush=True)
        return out_path
    base = dict(np.load(proc / "lhp_2026_dataset.npz", allow_pickle=True))
    X6 = base["X"]
    t_grid = base["t_grid"]
    play_ids = list(base["play_ids"])
    clips_dir = proc / "lhp_2026_clips"

    N, T, _ = X6.shape
    head_ch = np.zeros((N, T), dtype=np.float64)
    for i, pid in enumerate(play_ids):
        df = pd.read_parquet(clips_dir / f"{pid}.parquet")
        torso = float(np.hypot(df["neck_x"] - df["hip_center_x"], df["neck_y"] - df["hip_center_y"]).median())
        if torso <= 1.0:
            continue
        mid_ear_x = 0.5 * (df["left_ear_x"] + df["right_ear_x"])
        hy = ((df["nose_x"] - mid_ear_x) / torso).to_numpy()
        t = df["t_aligned"].to_numpy()
        curve = np.interp(t_grid, t, hy)
        head_ch[i] = curve - curve[0]  # anchor at t = 0.00 s

    X7 = np.concatenate([X6, head_ch[:, :, None]], axis=2)
    fnames7 = np.append(base["feature_names"], "Head Turn Δx (torso)")
    base["X"] = X7
    base["feature_names"] = fnames7
    np.savez(out_path, **base)
    print(f"[1/6] Built 7-channel 2026 dataset: X={X7.shape}, pitchers={len(base['pitcher_names'])}, pickoffs={int(base['y'].sum())}", flush=True)
    return out_path


def single_channel_auc_from_kron(
    X_te: np.ndarray,
    j_te: np.ndarray,
    y_te: np.ndarray,
    idata_mix: az.InferenceData,
    Phi: np.ndarray,
    t_grid: np.ndarray,
    feature_names: list[str],
    max_draws: int = 200,
) -> pd.DataFrame:
    """Strictly-causal marginal single-channel held-out ROC-AUC directly from the final Kronecker model."""
    post = idata_mix.posterior
    w_all = post["w"].stack(s=("chain", "draw")).transpose("s", "pitcher", "feature", "basis").values
    d_all = post["delta"].stack(s=("chain", "draw")).transpose("s", "pitcher", "feature", "basis").values
    gB = post["gamma_B"].stack(s=("chain", "draw")).values
    rB = post["rho_B"].stack(s=("chain", "draw")).values
    sB = post["L_DB_stds"].stack(s=("chain", "draw")).transpose("s", ...).values
    gF = post["gamma_F"].stack(s=("chain", "draw")).values
    rF = post["rho_F"].stack(s=("chain", "draw")).transpose("s", ...).values
    sF = post["L_DF_stds"].stack(s=("chain", "draw")).transpose("s", ...).values

    step = max(1, len(gB) // max_draws)
    w_all, d_all = w_all[::step], d_all[::step]
    gB, rB, sB = gB[::step], rB[::step], sB[::step]
    gF, rF, sF = gF[::step], rF[::step], sF[::step]
    S = len(gB)

    N, T, D = X_te.shape
    body_idx = get_body_idx(D)
    dist_mat = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    Phi_gram = Phi @ Phi.T
    eye = np.eye(T) * 1e-4
    c_half = -0.5 * np.log(2.0 * np.pi)

    auc_mat = np.zeros((D, T))
    for d in range(D):
        if d in body_idx:
            k = body_idx.index(d)
            gam, rho, sd = gB, rB, sB[:, k]
        else:
            k = FOOT_IDX.index(d)
            gam, rho, sd = gF, rF, sF[:, k]

        Ls, log_diags = [], []
        for s in range(S):
            cov = (sd[s] ** 2) * ((gam[s] ** 2) * Phi_gram + (rho[s] ** dist_mat)) + eye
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

        auc_mat[d] = evaluate_sequential_metrics(probs_d, y_te, t_grid)["roc_auc"].to_numpy()

    return pd.DataFrame(auc_mat.T, index=np.round(t_grid, 3), columns=feature_names)


def main():
    t0 = time.time()
    proc = ROOT / "data/processed"
    ds_path = build_7ch_dataset(proc)

    ds = dict(np.load(ds_path, allow_pickle=True))
    X, y, pidx = ds["X"], ds["y"], ds["pitcher_idx"]
    t_grid = ds["t_grid"]
    fnames = [f.split("(")[0].strip() for f in ds["feature_names"]]
    pnames = list(ds["pitcher_names"])
    pids = ds["pitcher_ids"]
    play_ids = list(ds["play_ids"])
    Phi = make_bspline_basis(t_grid, n_basis=6, degree=3)

    tr_idx, te_idx = stratified_within_pitcher_split(y, pidx, test_frac=0.25, seed=42)
    X_tr, X_te, _ = standardize_trajectories(X[tr_idx], X[te_idx])
    y_tr, y_te = y[tr_idx], y[te_idx]
    j_tr, j_te = pidx[tr_idx], pidx[te_idx]
    print(f"Split: {len(tr_idx)} train ({int(y_tr.sum())} pickoffs) / {len(te_idx)} held-out ({int(y_te.sum())} pickoffs)", flush=True)

    # 2. Hierarchical game-context prior on 19,154 2026 stretch events
    ev = pd.read_parquet(ROOT / "data/raw/lhp_2026_all_home_events.parquet")
    idata_prior = fit_or_load_context_prior(
        ev, pids, cache_path=proc / "lhp_2026_context_prior_idata.nc",
        draws=800, tune=800, chains=4, seed=42,
    )
    pi_tr = predict_context_priors([play_ids[i] for i in tr_idx], j_tr, ev, idata_prior)
    pi_te = predict_context_priors([play_ids[i] for i in te_idx], j_te, ev, idata_prior)
    print(f"[2/6] Context prior fitted ({(time.time()-t0)/60:.1f} min) | divergences={int(idata_prior.sample_stats['diverging'].sum())}", flush=True)

    # 3. Main 7-channel 2-Block Kronecker LKJ + 2-Mode Slide-Step model
    idata_mix = fit_or_load_kronecker_model(
        X_tr, j_tr, y_tr, Phi, len(pnames), bimodal=True,
        cache_path=proc / "lhp_2026_kron_mix_idata.nc",
        draws=500, tune=500, chains=4, seed=42,
    )
    print(f"[3/6] Main 7-ch Kron+2Mode model fitted ({(time.time()-t0)/60:.1f} min) | divergences={int(idata_mix.sample_stats['diverging'].sum())}", flush=True)

    # 4. Leak-free 2-fold out-of-fold SafeBayes calibration on training set
    f0_sub, f1_sub = stratified_within_pitcher_split(y_tr, j_tr, test_frac=0.5, seed=101)
    oof_llr = np.zeros((len(tr_idx), len(t_grid)))
    for fold_i, (fit_s, val_s) in enumerate([(f0_sub, f1_sub), (f1_sub, f0_sub)]):
        id_cv = fit_or_load_kronecker_model(
            X_tr[fit_s], j_tr[fit_s], y_tr[fit_s], Phi, len(pnames), bimodal=True,
            cache_path=proc / f"lhp_2026_cv_fold{fold_i}_mix_idata.nc",
            draws=400, tune=400, chains=4, seed=42 + fold_i,
        )
        oof_llr[val_s] = sequential_llr_kronecker(X_tr[val_s], j_tr[val_s], id_cv, Phi, max_draws=200)
        print(f"  OOF fold {fold_i} done ({(time.time()-t0)/60:.1f} min)", flush=True)

    beta_oof = fit_safebayes_beta(oof_llr, y_tr, pi_tr, base_rate=0.04)
    llr_te = sequential_llr_kronecker(X_te, j_te, idata_mix, Phi, max_draws=250)
    probs_cal = combine_prior_and_llr(pi_te, llr_te, beta=beta_oof)
    m_cal = evaluate_sequential_metrics(probs_cal, y_te, t_grid)
    brier_cal, ll_cal = weighted_calibration_metrics(probs_cal, y_te, base_rate=0.04)
    np.savez(
        proc / "lhp_2026_v2_eval.npz",
        beta_oof=beta_oof, pi_tr=pi_tr, pi_te=pi_te, oof_llr=oof_llr,
        llr_te=llr_te, y_tr=y_tr, y_te=y_te, tr_idx=tr_idx, te_idx=te_idx,
    )
    print(f"[4/6] Calibration done ({(time.time()-t0)/60:.1f} min) | beta_oof={beta_oof:.3f} | peak AUC={m_cal['roc_auc'].max():.3f} | LogLoss@0.6s={ll_cal[18]:.4f}", flush=True)

    # 5. Marginal single-channel AUCs + pre-motion hierarchical model
    auc_ch = single_channel_auc_from_kron(X_te, j_te, y_te, idata_mix, Phi, t_grid, fnames, max_draws=200)
    auc_ch.to_parquet(proc / "lhp_2026_single_channel_auc.parquet")

    pre_path = proc / "lhp_2026_premotion_features.parquet"
    if pre_path.exists() and not (proc / "lhp_2026_clips").exists():
        pre_df = pd.read_parquet(pre_path)
    else:
        pre_df = extract_premotion_features(play_ids, pidx, y, pnames, proc / "lhp_2026_clips")
        pre_df.to_parquet(pre_path, index=False)
    pre_cols = ["glove_shift_pre", "hy_shift_pre", "hy_range", "hy_travel"]
    idata_pre = fit_or_load_premotion_hierarchical(
        pre_df, pre_cols, len(pnames),
        cache_path=proc / "lhp_2026_premotion_idata.nc",
        draws=800, tune=800, chains=4, seed=42,
    )
    print(f"[5/6] Single-channel AUCs & pre-motion fitted ({(time.time()-t0)/60:.1f} min) | pre divergences={int(idata_pre.sample_stats['diverging'].sum())}", flush=True)

    # 6. Leave-One-Pitcher-Out (LOPO) brand-new pitcher generalization across top 6 pitchers (>=10 pickoffs & >=10 pitches)
    cand_j = [
        j for j in range(len(pnames))
        if ((pidx == j) & (y == 1)).sum() >= 10 and ((pidx == j) & (y == 0)).sum() >= 10
    ]
    cand_j.sort(key=lambda j: int(((pidx == j) & (y == 1)).sum()), reverse=True)
    lopo_js = cand_j[:6]
    regimes = [
        ("0-shot (unseen)", 0, 0),
        ("0 pickoffs (+6 pitches)", 6, 0),
        ("1 pickoff (+6 pitches)", 6, 1),
        ("3 pickoffs (+6 pitches)", 6, 3),
        ("6 pickoffs (+6 pitches)", 6, 6),
    ]
    all_y = []
    all_probs = {r_i: [] for r_i in range(len(regimes))}
    rng = np.random.default_rng(42)

    for j_hold in lopo_js:
        keep_mask = pidx != j_hold
        old_js = sorted(np.unique(pidx[keep_mask]))
        j_map = {old: new for new, old in enumerate(old_js)}
        j_fit = np.array([j_map[int(v)] for v in pidx[keep_mask]])
        X_fit_raw, y_fit = X[keep_mask], y[keep_mask]
        X_hold_raw, y_hold = X[~keep_mask], y[~keep_mask]
        X_fit_std, X_hold_std, _ = standardize_trajectories(X_fit_raw, X_hold_raw)

        slug = pnames[j_hold].lower().replace(" ", "_")
        id_lopo = fit_or_load_model(
            X_fit_std, j_fit, y_fit, Phi, len(old_js), clip_cov=True,
            cache_path=proc / f"lopo_2026_{slug}_3level_idata.nc",
            draws=400, tune=400, chains=4, seed=42,
        )
        i0 = np.where(y_hold == 0)[0]
        i1 = np.where(y_hold == 1)[0]
        rng.shuffle(i0)
        rng.shuffle(i1)
        sup0, ev0 = i0[:6], i0[6:11]
        sup1, ev1 = i1[:6], i1[6:11]
        ev_idx = np.concatenate([ev0, ev1])
        all_y.append(y_hold[ev_idx])
        for r_i, (_, m0, m1) in enumerate(regimes):
            p_r = adapt_new_pitcher_probs(
                X_hold_std[ev_idx],
                X_hold_std[sup0[:m0]],
                X_hold_std[sup1[:m1]],
                id_lopo, Phi, prior_pi=0.04, max_draws=200, seed=42 + r_i,
            )
            all_probs[r_i].append(p_r)
        print(f"  LOPO {pnames[j_hold]} done ({(time.time()-t0)/60:.1f} min)", flush=True)

    y_eval_lopo = np.concatenate(all_y)
    lopo_payload = {
        "y_eval": y_eval_lopo,
        "regime_names": np.array([r[0] for r in regimes]),
        "pitchers": np.array([pnames[j] for j in lopo_js]),
    }
    for r_i in range(len(regimes)):
        lopo_payload[f"probs_{r_i}"] = np.vstack(all_probs[r_i])
    np.savez(proc / "lhp_2026_lopo_eval.npz", **lopo_payload)
    print(f"[6/6] ALL 2026 MODELS FINISHED in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
