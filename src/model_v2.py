import logging
from pathlib import Path
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, logsumexp

BODY_IDX_6 = [0, 1, 2, 5]     # Lead Knee Lift, Hip Width dx, Shoulder Width dx, Lead Ankle dx
BODY_IDX_7 = [0, 1, 2, 5, 6]  # + Head Turn dx
BODY_IDX = BODY_IDX_6
FOOT_IDX = [3, 4]             # Lead Foot Angle, Back Foot Angle


def get_body_idx(n_features: int) -> list[int]:
    """Return body-block channel indices for either 6-channel (2025) or 7-channel (+Head Turn) data."""
    return BODY_IDX_7 if n_features >= 7 else BODY_IDX_6


def fit_or_load_context_prior(
    events_df: pd.DataFrame,
    pitcher_ids: list[int] | np.ndarray,
    cache_path: Path | None = None,
    draws: int = 800,
    tune: int = 800,
    chains: int = 4,
    seed: int = 42,
) -> az.InferenceData:
    """Hierarchical logistic game-context prior pi(pitcher, disengagements, count) on 2B-open plays."""
    if cache_path is not None and cache_path.exists():
        return az.from_netcdf(cache_path)

    logging.getLogger("pymc").setLevel(logging.ERROR)
    pid_to_j = {int(pid): j for j, pid in enumerate(pitcher_ids)}
    ev = events_df.drop_duplicates("play_id").copy()
    ev_open = ev[(~ev["on_2b"]) & (ev["pitcher_id"].isin(pid_to_j))].copy()
    j_ev = ev_open["pitcher_id"].map(pid_to_j).astype(int).to_numpy()
    y_ev = (ev_open["action"] == "pickoff_1b").astype(int).to_numpy()
    d1 = (ev_open["prior_disengagements"] == 1).astype(float).to_numpy()
    d2 = (ev_open["prior_disengagements"] >= 2).astype(float).to_numpy()
    balls = ev_open["pre_balls"].to_numpy(dtype=float) - 1.0
    strikes = ev_open["pre_strikes"].to_numpy(dtype=float) - 1.0

    with pm.Model() as model:
        a0 = pm.Normal("a0", mu=-2.8, sigma=1.0)
        sigma_a = pm.HalfNormal("sigma_a", sigma=0.8)
        z_a = pm.Normal("z_a", mu=0.0, sigma=1.0, shape=len(pitcher_ids))
        a_j = pm.Deterministic("a_j", a0 + sigma_a * z_a)

        b_d1 = pm.Normal("b_d1", mu=0.0, sigma=0.8)
        b_d2 = pm.Normal("b_d2", mu=-0.5, sigma=0.8)
        b_balls = pm.Normal("b_balls", mu=0.0, sigma=0.5)
        b_strikes = pm.Normal("b_strikes", mu=0.0, sigma=0.5)

        logit_p = a_j[j_ev] + b_d1 * d1 + b_d2 * d2 + b_balls * balls + b_strikes * strikes
        pm.Bernoulli("obs", logit_p=logit_p, observed=y_ev)
        idata = pm.sample(
            draws=draws, tune=tune, chains=chains,
            target_accept=0.92, random_seed=seed, progressbar=False,
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        idata.to_netcdf(cache_path)
    return idata


def predict_context_priors(
    play_ids: list[str] | np.ndarray,
    pitcher_idx: np.ndarray,
    events_df: pd.DataFrame,
    idata_prior: az.InferenceData,
    on_2b_prior: float = 0.001,
) -> np.ndarray:
    """Compute posterior-mean game-context prior pi_n for each clip play_id."""
    ev = events_df.drop_duplicates("play_id").set_index("play_id")
    post = idata_prior.posterior
    a_j = post["a_j"].stack(s=("chain", "draw")).values          # (J, S)
    b_d1 = post["b_d1"].stack(s=("chain", "draw")).values        # (S,)
    b_d2 = post["b_d2"].stack(s=("chain", "draw")).values
    b_b = post["b_balls"].stack(s=("chain", "draw")).values
    b_s = post["b_strikes"].stack(s=("chain", "draw")).values

    priors = np.empty(len(play_ids), dtype=float)
    for i, pid_str in enumerate(play_ids):
        row = ev.loc[pid_str]
        if bool(row["on_2b"]):
            priors[i] = on_2b_prior
        else:
            lp = (
                a_j[int(pitcher_idx[i])]
                + b_d1 * float(row["prior_disengagements"] == 1)
                + b_d2 * float(row["prior_disengagements"] >= 2)
                + b_b * (float(row["pre_balls"]) - 1.0)
                + b_s * (float(row["pre_strikes"]) - 1.0)
            )
            priors[i] = float(np.mean(expit(lp)))
    return priors


def _kronecker_block_ll_pt(E, L_T, L_D):
    """Exact Matrix-Normal log-likelihood per clip for residual tensor E of shape (N, T, D)."""
    N, T, D = E.shape
    E_2d = E.dimshuffle(1, 0, 2).reshape((T, N * D))
    Y_2d = pt.linalg.solve_triangular(L_T, E_2d, lower=True)
    Y = Y_2d.reshape((T, N, D)).dimshuffle(1, 0, 2)

    Y_d = Y.dimshuffle(2, 0, 1).reshape((D, N * T))
    Z_d = pt.linalg.solve_triangular(L_D, Y_d, lower=True)
    Z = Z_d.reshape((D, N, T)).dimshuffle(1, 2, 0)

    logdet_T = pt.sum(pt.log(pt.diag(L_T)))
    logdet_D = pt.sum(pt.log(pt.diag(L_D)))
    const = -0.5 * T * D * np.log(2.0 * np.pi) - D * logdet_T - T * logdet_D
    return const - 0.5 * pt.sum(Z ** 2, axis=(1, 2))


def build_kronecker_model(
    X: np.ndarray,
    pitcher_idx: np.ndarray,
    y: np.ndarray,
    Phi: np.ndarray,
    n_pitchers: int,
    bimodal: bool = True,
) -> pm.Model:
    """Hierarchical B-spline + 2-Block Kronecker LKJ covariance + optional 2-mode delivery mixture."""
    N, T, D = X.shape
    K = Phi.shape[1]
    body_idx = get_body_idx(D)
    dist_mat = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :]).astype(np.float64)
    Phi_gram = (Phi @ Phi.T).astype(np.float64)

    coords = {
        "pitcher": np.arange(n_pitchers),
        "feature": np.arange(D),
        "basis": np.arange(K),
        "body_ch": np.arange(len(body_idx)),
        "foot_ch": np.arange(len(FOOT_IDX)),
    }
    with pm.Model(coords=coords) as model:
        mu_w = pm.Normal("mu_w", mu=0.0, sigma=1.5, dims=("feature", "basis"))
        sigma_w = pm.HalfNormal("sigma_w", sigma=0.5, dims="feature")
        mu_delta = pm.Normal("mu_delta", mu=0.0, sigma=1.5, dims=("feature", "basis"))
        sigma_delta = pm.HalfNormal("sigma_delta", sigma=0.5, dims="feature")

        z_w = pm.Normal("z_w", mu=0.0, sigma=1.0, dims=("pitcher", "feature", "basis"))
        z_delta = pm.Normal("z_delta", mu=0.0, sigma=1.0, dims=("pitcher", "feature", "basis"))

        w = pm.Deterministic("w", mu_w[None, :, :] + sigma_w[None, :, None] * z_w, dims=("pitcher", "feature", "basis"))
        delta = pm.Deterministic("delta", mu_delta[None, :, :] + sigma_delta[None, :, None] * z_delta, dims=("pitcher", "feature", "basis"))

        # Block B (coupled body/stride/head channels) & Block F (2 foot-angle channels)
        gamma_B = pm.HalfNormal("gamma_B", sigma=1.0)
        rho_B = pm.Beta("rho_B", alpha=3.0, beta=1.5)
        L_DB, _, _ = pm.LKJCholeskyCov(
            "L_DB", n=len(body_idx), eta=2.0,
            sd_dist=pm.HalfNormal.dist(sigma=0.8), compute_corr=True,
        )

        gamma_F = pm.HalfNormal("gamma_F", sigma=1.0)
        rho_F = pm.Beta("rho_F", alpha=3.0, beta=1.5)
        L_DF, _, _ = pm.LKJCholeskyCov(
            "L_DF", n=len(FOOT_IDX), eta=2.0,
            sd_dist=pm.HalfNormal.dist(sigma=0.8), compute_corr=True,
        )

        dist_pt = pt.as_tensor_variable(dist_mat)
        gram_pt = pt.as_tensor_variable(Phi_gram)
        eye_pt = pt.eye(T) * 1e-4

        L_TB = pt.linalg.cholesky((gamma_B ** 2) * gram_pt + (rho_B ** dist_pt) + eye_pt)
        L_TF = pt.linalg.cholesky((gamma_F ** 2) * gram_pt + (rho_F ** dist_pt) + eye_pt)

        Phi_pt = pt.as_tensor_variable(Phi)
        X_pt = pt.as_tensor_variable(X)
        w_ev = w[pitcher_idx] + y[:, None, None] * delta[pitcher_idx]
        mu0 = pt.einsum("tk,ndk->ntd", Phi_pt, w_ev)
        E0 = X_pt - mu0

        ll0 = (
            _kronecker_block_ll_pt(E0[:, :, body_idx], L_TB, L_DB)
            + _kronecker_block_ll_pt(E0[:, :, FOOT_IDX], L_TF, L_DF)
        )

        if not bimodal:
            pm.Potential("lik", pt.sum(ll0))
        else:
            # Identifiable Mode 1 (Slide-step / Quick move): strictly lower mid-delivery knee lift
            psi_raw = pm.Normal("psi_raw", mu=0.0, sigma=0.7, shape=(2, D, K))
            knee_drop = pm.HalfNormal("knee_drop", sigma=1.2, shape=(2, 3))
            psi = pt.set_subtensor(psi_raw[:, 0, 2:5], -knee_drop - 0.35)
            psi = pt.set_subtensor(psi[:, :, 0], 0.0)
            psi = pm.Deterministic("psi", psi)

            theta = pm.Beta("theta", alpha=1.0, beta=3.0, shape=(n_pitchers, 2))
            mu1 = pt.einsum("tk,ndk->ntd", Phi_pt, w_ev + psi[y])
            E1 = X_pt - mu1
            ll1 = (
                _kronecker_block_ll_pt(E1[:, :, body_idx], L_TB, L_DB)
                + _kronecker_block_ll_pt(E1[:, :, FOOT_IDX], L_TF, L_DF)
            )
            th_n = theta[pitcher_idx, y]
            ll_mix = pm.math.logaddexp(pt.log(1.0 - th_n) + ll0, pt.log(th_n) + ll1)
            pm.Potential("lik", pt.sum(ll_mix))

    return model


def fit_or_load_kronecker_model(
    X: np.ndarray,
    pitcher_idx: np.ndarray,
    y: np.ndarray,
    Phi: np.ndarray,
    n_pitchers: int,
    bimodal: bool = True,
    cache_path: Path | None = None,
    draws: int = 600,
    tune: int = 600,
    chains: int = 4,
    seed: int = 42,
) -> az.InferenceData:
    """Sample or load the 2-Block Kronecker LKJ (+ optional 2-mode mixture) model."""
    if cache_path is not None and cache_path.exists():
        return az.from_netcdf(cache_path)

    logging.getLogger("pymc").setLevel(logging.ERROR)
    model = build_kronecker_model(X, pitcher_idx, y, Phi, n_pitchers, bimodal=bimodal)
    with model:
        idata = pm.sample(
            draws=draws, tune=tune, chains=chains,
            target_accept=0.92, random_seed=seed, progressbar=False,
        )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        idata.to_netcdf(cache_path)
    return idata


def sequential_llr_kronecker(
    X_eval: np.ndarray,
    j_eval: np.ndarray,
    idata: az.InferenceData,
    Phi: np.ndarray,
    max_draws: int = 300,
) -> np.ndarray:
    """Exact strictly-causal sequential log-likelihood ratio log p(x_{1:t}|y=1) - log p(x_{1:t}|y=0)."""
    post = idata.posterior
    has_mix = "psi" in post
    T = Phi.shape[0]
    body_idx = get_body_idx(X_eval.shape[2])
    dist_mat = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    Phi_gram = Phi @ Phi.T
    eye = np.eye(T) * 1e-4

    w_all = post["w"].stack(s=("chain", "draw")).transpose("s", "pitcher", "feature", "basis").values
    d_all = post["delta"].stack(s=("chain", "draw")).transpose("s", "pitcher", "feature", "basis").values
    gB = post["gamma_B"].stack(s=("chain", "draw")).values
    rB = post["rho_B"].stack(s=("chain", "draw")).values
    LDB = post["L_DB"].stack(s=("chain", "draw")).transpose("s", ...).values
    gF = post["gamma_F"].stack(s=("chain", "draw")).values
    rF = post["rho_F"].stack(s=("chain", "draw")).values
    LDF = post["L_DF"].stack(s=("chain", "draw")).transpose("s", ...).values
    if has_mix:
        psi_all = post["psi"].stack(s=("chain", "draw")).transpose("s", ...).values
        th_all = post["theta"].stack(s=("chain", "draw")).transpose("s", ...).values

    step = max(1, len(gB) // max_draws)
    w_all, d_all = w_all[::step], d_all[::step]
    gB, rB, LDB = gB[::step], rB[::step], LDB[::step]
    gF, rF, LDF = gF[::step], rF[::step], LDF[::step]
    if has_mix:
        psi_all, th_all = psi_all[::step], th_all[::step]
    S = len(gB)

    def _unpack_chol(packed, dim):
        M = np.zeros((S, dim, dim))
        tril = np.tril_indices(dim)
        M[:, tril[0], tril[1]] = packed
        return M

    LDB_m = _unpack_chol(LDB, len(body_idx))
    LDF_m = _unpack_chol(LDF, len(FOOT_IDX))
    LTB_m = np.array([np.linalg.cholesky((gB[s] ** 2) * Phi_gram + (rB[s] ** dist_mat) + eye) for s in range(S)])
    LTF_m = np.array([np.linalg.cholesky((gF[s] ** 2) * Phi_gram + (rF[s] ** dist_mat) + eye) for s in range(S)])

    def _causal_block_cumll(E, L_T, L_D):
        D = E.shape[1]
        Y = solve_triangular(L_T, E, lower=True)
        Z = solve_triangular(L_D, Y.T, lower=True).T
        step_ll = (
            -0.5 * D * np.log(2.0 * np.pi)
            - D * np.log(np.diag(L_T))
            - np.sum(np.log(np.diag(L_D)))
            - 0.5 * np.sum(Z ** 2, axis=1)
        )
        return np.cumsum(step_ll)

    llr_out = np.empty((len(X_eval), T))
    for n in range(len(X_eval)):
        x = X_eval[n]
        j = int(j_eval[n])
        w_s = w_all[:, j]
        d_s = d_all[:, j]
        mu0_f = np.einsum("tk,sdk->std", Phi, w_s)
        mu1_f = np.einsum("tk,sdk->std", Phi, w_s + d_s)
        if has_mix:
            mu0_q = np.einsum("tk,sdk->std", Phi, w_s + psi_all[:, 0])
            mu1_q = np.einsum("tk,sdk->std", Phi, w_s + d_s + psi_all[:, 1])

        ll0_s = np.empty((S, T))
        ll1_s = np.empty((S, T))
        for s in range(S):
            e0f = x - mu0_f[s]
            e1f = x - mu1_f[s]
            c0f = _causal_block_cumll(e0f[:, body_idx], LTB_m[s], LDB_m[s]) + _causal_block_cumll(e0f[:, FOOT_IDX], LTF_m[s], LDF_m[s])
            c1f = _causal_block_cumll(e1f[:, body_idx], LTB_m[s], LDB_m[s]) + _causal_block_cumll(e1f[:, FOOT_IDX], LTF_m[s], LDF_m[s])
            if not has_mix:
                ll0_s[s] = c0f
                ll1_s[s] = c1f
            else:
                e0q = x - mu0_q[s]
                e1q = x - mu1_q[s]
                c0q = _causal_block_cumll(e0q[:, body_idx], LTB_m[s], LDB_m[s]) + _causal_block_cumll(e0q[:, FOOT_IDX], LTF_m[s], LDF_m[s])
                c1q = _causal_block_cumll(e1q[:, body_idx], LTB_m[s], LDB_m[s]) + _causal_block_cumll(e1q[:, FOOT_IDX], LTF_m[s], LDF_m[s])
                t0, t1 = th_all[s, j, 0], th_all[s, j, 1]
                ll0_s[s] = np.logaddexp(np.log(1.0 - t0) + c0f, np.log(t0) + c0q)
                ll1_s[s] = np.logaddexp(np.log(1.0 - t1) + c1f, np.log(t1) + c1q)

        lp0 = logsumexp(ll0_s, axis=0) - np.log(S)
        lp1 = logsumexp(ll1_s, axis=0) - np.log(S)
        llr_out[n] = lp1 - lp0
    return llr_out


def combine_prior_and_llr(prior_vec: np.ndarray, llr: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """Apply SafeBayes tempered Bayes rule: sigmoid(logit(pi_n) + beta * LLR_{n,t})."""
    return expit(logit(np.clip(prior_vec, 1e-6, 1.0 - 1e-6))[:, None] + beta * llr)


def fit_safebayes_beta(
    oof_llr: np.ndarray,
    y_train: np.ndarray,
    prior_train: np.ndarray,
    base_rate: float = 0.04,
    t_start_idx: int = 6,
) -> float:
    """Estimate SafeBayes inverse-temperature beta on out-of-fold training LLRs."""
    w = np.where(y_train == 1, base_rate / (y_train == 1).mean(), (1.0 - base_rate) / (y_train == 0).mean())
    w /= w.sum()
    lp0 = logit(np.clip(prior_train, 1e-6, 1.0 - 1e-6))

    def _loss(beta):
        tot = 0.0
        for ti in range(t_start_idx, oof_llr.shape[1]):
            p = np.clip(expit(lp0 + beta * oof_llr[:, ti]), 1e-6, 1.0 - 1e-6)
            tot += -np.sum(w * (y_train * np.log(p) + (1.0 - y_train) * np.log(1.0 - p)))
        return tot / (oof_llr.shape[1] - t_start_idx)

    res = minimize_scalar(_loss, bounds=(0.01, 1.0), method="bounded")
    return float(res.x)


def weighted_calibration_metrics(
    probs: np.ndarray, y_true: np.ndarray, base_rate: float = 0.04
) -> tuple[np.ndarray, np.ndarray]:
    """MLB base-rate importance-weighted Brier score and Log-loss at every frame t."""
    w = np.where(y_true == 1, base_rate / (y_true == 1).mean(), (1.0 - base_rate) / (y_true == 0).mean())
    w /= w.sum()
    c = np.clip(probs, 1e-6, 1.0 - 1e-6)
    T = probs.shape[1]
    brier = np.array([float(np.sum(w * (c[:, ti] - y_true) ** 2)) for ti in range(T)])
    logloss = np.array([float(-np.sum(w * (y_true * np.log(c[:, ti]) + (1.0 - y_true) * np.log(1.0 - c[:, ti])))) for ti in range(T)])
    return brier, logloss
