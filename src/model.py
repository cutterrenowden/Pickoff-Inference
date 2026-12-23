from pathlib import Path
import logging
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.interpolate import BSpline
from scipy.linalg import solve_triangular
from scipy.special import gammaln, logsumexp


def make_bspline_basis(t_grid: np.ndarray, n_basis: int = 6, degree: int = 3) -> np.ndarray:
    """Clamped B-spline basis matrix Phi of shape (T, K)."""
    t0, t1 = float(t_grid[0]), float(t_grid[-1])
    n_internal = n_basis - degree - 1
    if n_internal < 0:
        raise ValueError("n_basis must be >= degree + 1")
    internal = np.linspace(t0, t1, n_internal + 2)[1:-1] if n_internal > 0 else np.array([])
    knots = np.concatenate([np.repeat(t0, degree + 1), internal, np.repeat(t1, degree + 1)])
    Phi = np.column_stack([
        BSpline.basis_element(knots[k : k + degree + 2], extrapolate=False)(t_grid)
        for k in range(n_basis)
    ])
    Phi = np.nan_to_num(Phi, nan=0.0)
    Phi[-1, -1] = 1.0
    return Phi


def _sample_ar1(rng: np.random.Generator, n_samples: int, T: int, rho: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Sample stationary AR(1) residuals of shape (n_samples, T, D)."""
    D = len(rho)
    e = np.zeros((n_samples, T, D))
    marg_sd = sigma / np.sqrt(1.0 - rho**2)
    e[:, 0, :] = rng.normal(0.0, marg_sd, size=(n_samples, D))
    for t in range(1, T):
        e[:, t, :] = rho * e[:, t - 1, :] + rng.normal(0.0, sigma, size=(n_samples, D))
    return e


def simulate_synthetic_dataset(seed: int = 42) -> dict:
    """Simulate 10 pitchers with realistic pickoff sparsity (14 down to 0) and AR(1) trajectories."""
    rng = np.random.default_rng(seed)
    t_grid = np.linspace(0.0, 0.8, 25)  # 30 Hz over 0.8s
    T = len(t_grid)
    K = 6
    D = 2  # [lead_knee_lift, lead_foot_angle_rad]
    Phi = make_bspline_basis(t_grid, n_basis=K, degree=3)

    # True population spline weights (D, K)
    # Channel 0 (knee lift): rises smoothly from 0 -> ~0.8 -> back down; pickoff lifts higher/later
    # Channel 1 (foot angle, rad): slight negative dip on pitch; pickoff diverges positively after t~0.18s
    mu_w = np.array([
        [0.00, 0.15, 0.75, 0.90, 0.35, 0.05],
        [0.00, -0.05, -0.35, -0.25, 0.10, -0.10],
    ])
    mu_delta = np.array([
        [0.00, 0.00, 0.05, 0.45, 0.55, 0.35],
        [0.00, 0.02, 0.30, 0.85, 0.90, 0.70],
    ])

    sigma_w = np.array([0.16, 0.15])
    sigma_delta = np.array([0.14, 0.18])
    rho = np.array([0.85, 0.82])
    sigma = np.array([0.06, 0.08])

    J = 10
    n_pitches_train = [25] * J
    n_pickoffs_train = [14, 12, 8, 6, 4, 3, 2, 1, 1, 0]  # Pitcher 9 has 0 training pickoffs

    w_true = mu_w[None, :, :] + rng.normal(0.0, sigma_w[None, :, None], size=(J, D, K))
    delta_true = mu_delta[None, :, :] + rng.normal(0.0, sigma_delta[None, :, None], size=(J, D, K))
    # Keep t=0 anchored near 0 (set position)
    w_true[:, :, 0] *= 0.15
    delta_true[:, :, 0] *= 0.10

    def _draw_split(n_p_list, n_po_list):
        X_list, j_list, y_list = [], [], []
        for j in range(J):
            for y_val, count in [(0, n_p_list[j]), (1, n_po_list[j])]:
                if count == 0:
                    continue
                weights = w_true[j] + y_val * delta_true[j]  # (D, K)
                mean_curve = (Phi @ weights.T)[None, :, :]   # (1, T, D)
                noise = _sample_ar1(rng, count, T, rho, sigma)
                X_list.append(mean_curve + noise)
                j_list.append(np.full(count, j, dtype=int))
                y_list.append(np.full(count, y_val, dtype=int))
        return np.concatenate(X_list, axis=0), np.concatenate(j_list), np.concatenate(y_list)

    X_train, j_train, y_train = _draw_split(n_pitches_train, n_pickoffs_train)
    X_test, j_test, y_test = _draw_split([10] * J, [10] * J)

    return {
        "t_grid": t_grid,
        "Phi": Phi,
        "feature_names": ["Lead Knee Lift (torso units)", "Lead Foot Angle (rad)"],
        "J": J,
        "n_pickoffs_train": n_pickoffs_train,
        "X_train": X_train,
        "j_train": j_train,
        "y_train": y_train,
        "X_test": X_test,
        "j_test": j_test,
        "y_test": y_test,
        "truth": {
            "mu_w": mu_w,
            "mu_delta": mu_delta,
            "sigma_w": sigma_w,
            "sigma_delta": sigma_delta,
            "rho": rho,
            "sigma": sigma,
            "w": w_true,
            "delta": delta_true,
        },
    }


def build_hierarchical_model(
    X: np.ndarray,
    pitcher_idx: np.ndarray,
    y: np.ndarray,
    Phi: np.ndarray,
    n_pitchers: int,
    clip_cov: bool = False,
) -> pm.Model:
    """Non-centered hierarchical B-spline + AR(1) (and optional clip-level curve covariance) model."""
    N, T, D = X.shape
    K = Phi.shape[1]

    coords = {
        "pitcher": np.arange(n_pitchers),
        "feature": np.arange(D),
        "basis": np.arange(K),
        "obs": np.arange(N),
        "time": np.arange(T),
        "time_trans": np.arange(T - 1),
    }

    with pm.Model(coords=coords) as model:
        # Population-level spline weights & between-pitcher SDs
        mu_w = pm.Normal("mu_w", mu=0.0, sigma=1.5, dims=("feature", "basis"))
        sigma_w = pm.HalfNormal("sigma_w", sigma=0.5, dims="feature")

        mu_delta = pm.Normal("mu_delta", mu=0.0, sigma=1.5, dims=("feature", "basis"))
        sigma_delta = pm.HalfNormal("sigma_delta", sigma=0.5, dims="feature")

        # Non-centered per-pitcher parameters
        z_w = pm.Normal("z_w", mu=0.0, sigma=1.0, dims=("pitcher", "feature", "basis"))
        z_delta = pm.Normal("z_delta", mu=0.0, sigma=1.0, dims=("pitcher", "feature", "basis"))

        w = pm.Deterministic("w", mu_w[None, :, :] + sigma_w[None, :, None] * z_w, dims=("pitcher", "feature", "basis"))
        delta = pm.Deterministic("delta", mu_delta[None, :, :] + sigma_delta[None, :, None] * z_delta, dims=("pitcher", "feature", "basis"))

        # Mean trajectory mu[n, t, d] = sum_k Phi[t, k] * (w[j_n, d, k] + y_n * delta[j_n, d, k])
        event_weights = w[pitcher_idx] + y[:, None, None] * delta[pitcher_idx]  # (N, D, K)
        Phi_pt = pt.as_tensor_variable(Phi)  # (T, K)
        mu = pt.einsum("tk,ndk->ntd", Phi_pt, event_weights)  # (N, T, D)

        if clip_cov:
            # 3-level variance: between-pitcher (tau) + within-pitcher clip curve (gamma) + AR(1) jitter
            gamma = pm.HalfNormal("gamma", sigma=0.8, dims="feature")
            rho = pm.Beta("rho", alpha=3.0, beta=1.5, dims="feature")
            sigma = pm.HalfNormal("sigma", sigma=0.4, dims="feature")

            dist_pt = pt.as_tensor_variable(np.abs(np.arange(T)[:, None] - np.arange(T)[None, :]).astype(np.float64))
            gram_pt = pt.as_tensor_variable((Phi @ Phi.T).astype(np.float64))
            eye_pt = pt.eye(T) * 1e-5

            for d in range(D):
                ar_var = (sigma[d] ** 2) / (1.0 - rho[d] ** 2)
                cov_d = (gamma[d] ** 2) * gram_pt + ar_var * (rho[d] ** dist_pt) + eye_pt
                chol_d = pt.linalg.cholesky(cov_d)
                pm.MvNormal(f"obs_d{d}", mu=mu[:, :, d], chol=chol_d, observed=X[:, :, d])
        else:
            # Stationary AR(1) residual parameters per feature
            rho = pm.Beta("rho", alpha=4.0, beta=1.2, dims="feature")
            sigma = pm.HalfNormal("sigma", sigma=0.5, dims="feature")
            marg_sd = sigma / pt.sqrt(1.0 - rho**2)
            innov_mean = mu[:, 1:, :] + rho[None, None, :] * (X[:, :-1, :] - mu[:, :-1, :])

            pm.Normal("obs_t0", mu=mu[:, 0, :], sigma=marg_sd[None, :], observed=X[:, 0, :], dims=("obs", "feature"))
            pm.Normal(
                "obs_trans",
                mu=innov_mean,
                sigma=sigma[None, None, :],
                observed=X[:, 1:, :],
                dims=("obs", "time_trans", "feature"),
            )

    return model


def fit_or_load_model(
    X: np.ndarray,
    pitcher_idx: np.ndarray,
    y: np.ndarray,
    Phi: np.ndarray,
    n_pitchers: int,
    cache_path: Path | None = None,
    draws: int = 800,
    tune: int = 800,
    chains: int = 4,
    seed: int = 42,
    clip_cov: bool = False,
) -> az.InferenceData:
    """Sample the PyMC model with NUTS, caching posterior draws to NetCDF."""
    if cache_path is not None and cache_path.exists():
        return az.from_netcdf(cache_path)

    logging.getLogger("pymc").setLevel(logging.ERROR)
    model = build_hierarchical_model(X, pitcher_idx, y, Phi, n_pitchers, clip_cov=clip_cov)
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=0.92,
            random_seed=seed,
            progressbar=False,
        )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        idata.to_netcdf(cache_path)
    return idata


def _cum_loglik_draws(
    x_obs: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    rho_s: np.ndarray,
    sig_s: np.ndarray,
    Phi: np.ndarray,
    gam_s: np.ndarray | None = None,
    ar1: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact strictly-causal cumulative log-likelihood over t=1..T for S posterior draws."""
    S, T, D = mu0.shape
    c_half = -0.5 * np.log(2.0 * np.pi)

    if gam_s is not None and ar1:
        dist_mat = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
        Phi_gram = Phi @ Phi.T
        eye = np.eye(T) * 1e-5
        cum_ll0 = np.zeros((S, T))
        cum_ll1 = np.zeros((S, T))
        for s in range(S):
            ll0_s = np.zeros(T)
            ll1_s = np.zeros(T)
            for d in range(D):
                ar_var = (sig_s[s, d] ** 2) / (1.0 - rho_s[s, d] ** 2)
                cov = (gam_s[s, d] ** 2) * Phi_gram + ar_var * (rho_s[s, d] ** dist_mat) + eye
                L = np.linalg.cholesky(cov)
                log_diag = np.log(np.diag(L))
                z0 = solve_triangular(L, x_obs[:, d] - mu0[s, :, d], lower=True)
                z1 = solve_triangular(L, x_obs[:, d] - mu1[s, :, d], lower=True)
                ll0_s += c_half - log_diag - 0.5 * z0**2
                ll1_s += c_half - log_diag - 0.5 * z1**2
            cum_ll0[s] = np.cumsum(ll0_s)
            cum_ll1[s] = np.cumsum(ll1_s)
        return cum_ll0, cum_ll1

    def _ar1_or_iid(mu_curves):
        e = x_obs[None, :, :] - mu_curves  # (S, T, D)
        marg_sd = sig_s / np.sqrt(1.0 - rho_s**2)
        if gam_s is not None:
            # Marginal variance at each time t includes clip-curve variance gamma^2 * sum_k Phi_tk^2
            phi_sq = np.sum(Phi**2, axis=1)[None, :, None]  # (1, T, 1)
            tot_sd = np.sqrt((gam_s[:, None, :] ** 2) * phi_sq + marg_sd[:, None, :] ** 2)
            ll = np.sum(c_half - np.log(tot_sd) - 0.5 * (e / tot_sd) ** 2, axis=-1)
            return np.cumsum(ll, axis=1)
        ll = np.zeros((S, T))
        if ar1:
            ll[:, 0] = np.sum(c_half - np.log(marg_sd) - 0.5 * (e[:, 0, :] / marg_sd) ** 2, axis=-1)
            innov = e[:, 1:, :] - rho_s[:, None, :] * e[:, :-1, :]
            ll[:, 1:] = np.sum(c_half - np.log(sig_s[:, None, :]) - 0.5 * (innov / sig_s[:, None, :]) ** 2, axis=-1)
        else:
            ll = np.sum(c_half - np.log(marg_sd[:, None, :]) - 0.5 * (e / marg_sd[:, None, :]) ** 2, axis=-1)
        return np.cumsum(ll, axis=1)

    return _ar1_or_iid(mu0), _ar1_or_iid(mu1)


def sequential_posterior_probs(
    x_obs: np.ndarray,
    pitcher_id: int | None,
    idata: az.InferenceData,
    Phi: np.ndarray,
    prior_pi: float = 0.04,
    ar1: bool = True,
    max_draws: int = 400,
    seed: int = 42,
) -> np.ndarray:
    """Exact sequential P(y=1 | x_{1:t}) for t=1..T marginalized over posterior draws.

    If pitcher_id is None, marginalizes over a brand-new unseen pitcher drawn from the
    hierarchical population prior (w_new ~ N(mu_w, sigma_w^2), delta_new ~ N(mu_delta, sigma_delta^2)).
    """
    post = idata.posterior
    rho_s = post["rho"].stack(sample=("chain", "draw")).transpose("sample", "feature").values
    sig_s = post["sigma"].stack(sample=("chain", "draw")).transpose("sample", "feature").values
    has_gam = "gamma" in post
    gam_s = post["gamma"].stack(sample=("chain", "draw")).transpose("sample", "feature").values if has_gam else None

    if pitcher_id is not None:
        w_s = post["w"].sel(pitcher=pitcher_id).stack(sample=("chain", "draw")).transpose("sample", "feature", "basis").values
        d_s = post["delta"].sel(pitcher=pitcher_id).stack(sample=("chain", "draw")).transpose("sample", "feature", "basis").values
        step = max(1, len(w_s) // max_draws)
        w_s, d_s, rho_s, sig_s = w_s[::step], d_s[::step], rho_s[::step], sig_s[::step]
        if has_gam:
            gam_s = gam_s[::step]
    else:
        rng = np.random.default_rng(seed)
        mu_w = post["mu_w"].stack(sample=("chain", "draw")).transpose("sample", "feature", "basis").values
        sigma_w = post["sigma_w"].stack(sample=("chain", "draw")).transpose("sample", "feature").values
        mu_d = post["mu_delta"].stack(sample=("chain", "draw")).transpose("sample", "feature", "basis").values
        sigma_d = post["sigma_delta"].stack(sample=("chain", "draw")).transpose("sample", "feature").values
        step = max(1, len(mu_w) // max_draws)
        mu_w, sigma_w = mu_w[::step], sigma_w[::step]
        mu_d, sigma_d = mu_d[::step], sigma_d[::step]
        rho_s, sig_s = rho_s[::step], sig_s[::step]
        if has_gam:
            gam_s = gam_s[::step]
        reps = 3
        mu_w = np.repeat(mu_w, reps, axis=0)
        sigma_w = np.repeat(sigma_w, reps, axis=0)
        mu_d = np.repeat(mu_d, reps, axis=0)
        sigma_d = np.repeat(sigma_d, reps, axis=0)
        rho_s = np.repeat(rho_s, reps, axis=0)
        sig_s = np.repeat(sig_s, reps, axis=0)
        if has_gam:
            gam_s = np.repeat(gam_s, reps, axis=0)
        w_s = mu_w + sigma_w[:, :, None] * rng.normal(size=mu_w.shape)
        d_s = mu_d + sigma_d[:, :, None] * rng.normal(size=mu_d.shape)

    S = len(w_s)
    mu0 = np.einsum("tk,sdk->std", Phi, w_s)
    mu1 = np.einsum("tk,sdk->std", Phi, w_s + d_s)
    cum_ll0, cum_ll1 = _cum_loglik_draws(x_obs, mu0, mu1, rho_s, sig_s, Phi, gam_s=gam_s, ar1=ar1)

    log_p0 = logsumexp(cum_ll0, axis=0) - np.log(S)
    log_p1 = logsumexp(cum_ll1, axis=0) - np.log(S)
    log_num = np.log(prior_pi) + log_p1
    log_den = np.logaddexp(log_num, np.log(1.0 - prior_pi) + log_p0)
    return np.exp(log_num - log_den)


def adapt_new_pitcher_probs(
    X_test: np.ndarray,
    X_support_pitches: np.ndarray,
    X_support_pickoffs: np.ndarray,
    idata: az.InferenceData,
    Phi: np.ndarray,
    prior_pi: float = 0.04,
    max_draws: int = 300,
    seed: int = 42,
) -> np.ndarray:
    """Exact conjugate Bayesian update of (w_new, delta_new) for an unseen pitcher given support clips.

    Works for 0-shot (M0=0, M1=0), 0-pickoff partial pooling (M0>0, M1=0), and k-shot (M0>0, M1=k).
    """
    rng = np.random.default_rng(seed)
    post = idata.posterior
    mu_w = post["mu_w"].stack(sample=("chain", "draw")).transpose("sample", "feature", "basis").values
    sigma_w = post["sigma_w"].stack(sample=("chain", "draw")).transpose("sample", "feature").values
    mu_d = post["mu_delta"].stack(sample=("chain", "draw")).transpose("sample", "feature", "basis").values
    sigma_d = post["sigma_delta"].stack(sample=("chain", "draw")).transpose("sample", "feature").values
    rho_s = post["rho"].stack(sample=("chain", "draw")).transpose("sample", "feature").values
    sig_s = post["sigma"].stack(sample=("chain", "draw")).transpose("sample", "feature").values
    has_gam = "gamma" in post
    gam_s = post["gamma"].stack(sample=("chain", "draw")).transpose("sample", "feature").values if has_gam else None

    step = max(1, len(mu_w) // max_draws)
    mu_w, sigma_w = mu_w[::step], sigma_w[::step]
    mu_d, sigma_d = mu_d[::step], sigma_d[::step]
    rho_s, sig_s = rho_s[::step], sig_s[::step]
    if has_gam:
        gam_s = gam_s[::step]

    S, D, K = mu_w.shape
    T = Phi.shape[0]
    M0 = len(X_support_pitches)
    M1 = len(X_support_pickoffs)
    sum_x0 = X_support_pitches.sum(axis=0) if M0 > 0 else np.zeros((T, D))
    sum_x1 = X_support_pickoffs.sum(axis=0) if M1 > 0 else np.zeros((T, D))

    dist_mat = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    Phi_gram = Phi @ Phi.T
    eye_T = np.eye(T) * 1e-5
    eye_K = np.eye(K)

    # Precompute Cholesky factors L[s, d] and draw adapted (w_new, delta_new) per posterior draw
    reps = 3
    S_eff = S * reps
    w_s = np.empty((S_eff, D, K))
    d_s = np.empty((S_eff, D, K))
    L_cache = np.empty((S, D, T, T))

    for s in range(S):
        for d in range(D):
            ar_var = (sig_s[s, d] ** 2) / (1.0 - rho_s[s, d] ** 2)
            g2 = (gam_s[s, d] ** 2) if has_gam else 0.0
            cov = g2 * Phi_gram + ar_var * (rho_s[s, d] ** dist_mat) + eye_T
            L = np.linalg.cholesky(cov)
            L_cache[s, d] = L

            # Exact conjugate Gaussian posterior over [w; delta] in R^{2K}
            L_inv_Phi = solve_triangular(L, Phi, lower=True)  # (T, K)
            P = L_inv_Phi.T @ L_inv_Phi                       # Phi^T Sigma^{-1} Phi

            sw_inv2 = 1.0 / (sigma_w[s, d] ** 2 + 1e-8)
            sd_inv2 = 1.0 / (sigma_d[s, d] ** 2 + 1e-8)

            Prec = np.zeros((2 * K, 2 * K))
            Prec[:K, :K] = sw_inv2 * eye_K + (M0 + M1) * P
            Prec[:K, K:] = M1 * P
            Prec[K:, :K] = M1 * P
            Prec[K:, K:] = sd_inv2 * eye_K + M1 * P

            rhs0 = L_inv_Phi.T @ solve_triangular(L, sum_x0[:, d] + sum_x1[:, d], lower=True) if (M0 + M1) > 0 else np.zeros(K)
            rhs1 = L_inv_Phi.T @ solve_triangular(L, sum_x1[:, d], lower=True) if M1 > 0 else np.zeros(K)
            eta = np.concatenate([sw_inv2 * mu_w[s, d] + rhs0, sd_inv2 * mu_d[s, d] + rhs1])

            L_prec = np.linalg.cholesky(Prec)
            mean_wd = solve_triangular(L_prec.T, solve_triangular(L_prec, eta, lower=True), lower=False)
            # Sample `reps` draws from N(mean_wd, Prec^{-1})
            z = rng.normal(size=(2 * K, reps))
            samples = mean_wd[:, None] + solve_triangular(L_prec.T, z, lower=False)  # (2K, reps)
            w_s[s * reps : (s + 1) * reps, d, :] = samples[:K, :].T
            d_s[s * reps : (s + 1) * reps, d, :] = samples[K:, :].T

    # Evaluate exact sequential probabilities on every test clip reusing L_cache!
    mu0 = np.einsum("tk,sdk->std", Phi, w_s)
    mu1 = np.einsum("tk,sdk->std", Phi, w_s + d_s)
    c_half = -0.5 * np.log(2.0 * np.pi)
    N_te = len(X_test)
    out = np.empty((N_te, T))

    for n in range(N_te):
        x_obs = X_test[n]
        cum_ll0 = np.zeros((S_eff, T))
        cum_ll1 = np.zeros((S_eff, T))
        for s in range(S):
            r0, r1 = s * reps, (s + 1) * reps
            ll0_r = np.zeros((reps, T))
            ll1_r = np.zeros((reps, T))
            for d in range(D):
                L = L_cache[s, d]
                log_diag = np.log(np.diag(L))[None, :]
                diff0 = (x_obs[:, d][None, :] - mu0[r0:r1, :, d]).T  # (T, reps)
                diff1 = (x_obs[:, d][None, :] - mu1[r0:r1, :, d]).T
                z0 = solve_triangular(L, diff0, lower=True).T       # (reps, T)
                z1 = solve_triangular(L, diff1, lower=True).T
                ll0_r += c_half - log_diag - 0.5 * z0**2
                ll1_r += c_half - log_diag - 0.5 * z1**2
            cum_ll0[r0:r1] = np.cumsum(ll0_r, axis=1)
            cum_ll1[r0:r1] = np.cumsum(ll1_r, axis=1)

        log_p0 = logsumexp(cum_ll0, axis=0) - np.log(S_eff)
        log_p1 = logsumexp(cum_ll1, axis=0) - np.log(S_eff)
        log_num = np.log(prior_pi) + log_p1
        log_den = np.logaddexp(log_num, np.log(1.0 - prior_pi) + log_p0)
        out[n] = np.exp(log_num - log_den)

    return out


def standardize_trajectories(
    X_train: np.ndarray, *others: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Scale each channel by its training-set RMS (preserving 0.0 quiet-set baseline)."""
    scales = np.sqrt(np.mean(X_train**2, axis=(0, 1)))
    scales = np.where(scales > 1e-6, scales, 1.0)
    out = [X_train / scales[None, None, :]]
    for arr in others:
        out.append(arr / scales[None, None, :])
    out.append(scales)
    return tuple(out)


def stratified_within_pitcher_split(
    y: np.ndarray,
    pitcher_idx: np.ndarray,
    test_frac: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out ~test_frac of clips per (pitcher, action) cell whenever count >= 2."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for j in np.unique(pitcher_idx):
        for a in (0, 1):
            idx = np.where((pitcher_idx == j) & (y == a))[0]
            if len(idx) == 0:
                continue
            idx = rng.permutation(idx)
            n_test = max(1, int(round(len(idx) * test_frac))) if len(idx) >= 2 else 0
            test_idx.extend(idx[:n_test].tolist())
            train_idx.extend(idx[n_test:].tolist())
    return np.sort(train_idx), np.sort(test_idx)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via rank statistics (no sklearn dependency)."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    # Average ranks for ties
    sorted_s = y_score[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def evaluate_sequential_metrics(
    probs: np.ndarray, y_true: np.ndarray, t_grid: np.ndarray
) -> pd.DataFrame:
    """Compute frame-by-frame ROC-AUC, Brier score, and Log-loss over t_grid."""
    rows = []
    eps = 1e-6
    for ti, t in enumerate(t_grid):
        p = np.clip(probs[:, ti], eps, 1.0 - eps)
        brier = float(np.mean((p - y_true) ** 2))
        logloss = float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))
        rows.append({
            "t_sec": float(t),
            "roc_auc": _roc_auc(y_true, p),
            "brier": brier,
            "log_loss": logloss,
            "mean_p_pickoff": float(p[y_true == 1].mean()),
            "mean_p_pitch": float(p[y_true == 0].mean()),
        })
    return pd.DataFrame(rows)


def compute_innovation_corr(
    X_std: np.ndarray,
    y: np.ndarray,
    pitcher_idx: np.ndarray,
    idata: az.InferenceData,
    Phi: np.ndarray,
) -> np.ndarray:
    """Posterior-mean AR(1) innovation residual correlation matrix across D feature channels."""
    w_mean = idata.posterior["w"].mean(dim=("chain", "draw")).values          # (J, D, K)
    d_mean = idata.posterior["delta"].mean(dim=("chain", "draw")).values      # (J, D, K)
    rho_mean = idata.posterior["rho"].mean(dim=("chain", "draw")).values      # (D,)

    weights = w_mean[pitcher_idx] + y[:, None, None] * d_mean[pitcher_idx]    # (N, D, K)
    mu = np.einsum("tk,ndk->ntd", Phi, weights)                               # (N, T, D)
    resid = X_std - mu                                                        # (N, T, D)
    innov = resid[:, 1:, :] - rho_mean[None, None, :] * resid[:, :-1, :]      # (N, T-1, D)
    D = X_std.shape[2]
    return np.corrcoef(innov.reshape(-1, D).T)
