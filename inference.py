"""Compare the distance model with the data: likelihood, best fit, exact grid and MCMC.

theta holds the unknowns: (Om, M_script) for LCDM and (Om, w, M_script) for wCDM.
L_chol is the Cholesky factor of the covariance matrix, computed once and reused
in every evaluation.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

import cosmology as cosmo

OM_RANGE = (0.0, 1.0)
W_RANGE = (-3.0, 0.0)
M_RANGE = (23.0, 24.5)


def cholesky_lower(cov):
    """Lower-triangular L with L @ L.T equal to the covariance."""
    # NumPy's version, because SciPy 1.18.1 left stray numbers above the diagonal here.
    # Fails with LinAlgError if the matrix is not a valid (positive-definite) covariance.
    return np.linalg.cholesky(0.5 * (cov + cov.T))


def chi2_correlated(m_obs, m_model, L_chol):
    """Chi-square with correlated errors: r^T C^-1 r, without inverting C."""
    r = m_obs - m_model
    whitened = solve_triangular(L_chol, r, lower=True, check_finite=False)
    return float(np.dot(whitened, whitened))


def log_prior_flat_lcdm(Om, M_script):
    """Flat prior: 0 inside the allowed box, minus infinity outside."""
    inside = OM_RANGE[0] <= Om <= OM_RANGE[1] and M_RANGE[0] <= M_script <= M_RANGE[1]
    return 0.0 if inside else -np.inf


def log_likelihood_flat_lcdm(Om, M_script, z_hd, z_hel, m_obs, L_chol):
    """Gaussian log-likelihood, up to a constant that does not depend on theta."""
    m_model = cosmo.m_model_flat_lcdm(z_hd, z_hel, Om, M_script)
    return -0.5 * chi2_correlated(m_obs, m_model, L_chol)


def log_posterior_flat_lcdm(theta, z_hd, z_hel, m_obs, L_chol):
    """Log of prior times likelihood, for theta = (Om, M_script)."""
    Om, M_script = theta
    log_prior = log_prior_flat_lcdm(Om, M_script)
    if not np.isfinite(log_prior):
        return -np.inf  # the model is not defined for impossible values such as Om < 0
    return log_prior + log_likelihood_flat_lcdm(Om, M_script, z_hd, z_hel, m_obs, L_chol)


def log_prior_flat_wcdm(Om, w, M_script):
    """The same box as for LCDM, with w between -3 and 0 as a third side."""
    inside = W_RANGE[0] <= w <= W_RANGE[1]
    return log_prior_flat_lcdm(Om, M_script) if inside else -np.inf


def log_likelihood_flat_wcdm(Om, w, M_script, z_hd, z_hel, m_obs, L_chol):
    """Gaussian log-likelihood for any constant w."""
    m_model = cosmo.m_model_flat_wcdm(z_hd, z_hel, Om, w, M_script)
    if not np.isfinite(m_model).all():
        return -np.inf
    return -0.5 * chi2_correlated(m_obs, m_model, L_chol)


def log_posterior_flat_wcdm(theta, z_hd, z_hel, m_obs, L_chol):
    """Log of prior times likelihood, for theta = (Om, w, M_script)."""
    Om, w, M_script = theta
    log_prior = log_prior_flat_wcdm(Om, w, M_script)
    if not np.isfinite(log_prior):
        return -np.inf
    return log_prior + log_likelihood_flat_wcdm(Om, w, M_script, z_hd, z_hel, m_obs, L_chol)


def log_posterior_many(thetas, log_prior, model, z_hd, z_hel, m_obs, L_chol):
    """Log-posterior of many points, one per row of thetas, for either model.

    Gives the same numbers as the functions above, but several times faster,
    because all points share one triangular solve.
    """
    log_post = np.array([log_prior(*theta) for theta in thetas])
    inside = np.isfinite(log_post)
    if inside.any():
        r = np.column_stack([m_obs - model(z_hd, z_hel, *theta) for theta in thetas[inside]])
        whitened = solve_triangular(L_chol, r, lower=True, check_finite=False)
        log_post[inside] -= 0.5 * np.sum(whitened ** 2, axis=0)
    return log_post


def best_fit(log_posterior, start):
    """Find the peak of a log-posterior. Returns (theta, chi2 at the peak).

    Chi-square is -2 times the log-posterior because the priors here are flat.
    """
    def objective(theta):
        value = log_posterior(theta)
        return -2.0 * value if np.isfinite(value) else 1e30

    if objective(start) >= 1e29:
        raise ValueError(f"The starting point {start} is outside the prior")
    result = minimize(objective, start, method="Nelder-Mead",
                      options={"xatol": 1e-6, "fatol": 1e-6})
    if not result.success:
        raise RuntimeError(f"The best-fit search failed: {result.message}")
    return result.x, float(result.fun)


@dataclass(frozen=True)
class GridPosterior:
    """Posterior on a grid. Rows of the 2D arrays follow Om, columns follow M_script."""

    Om: np.ndarray
    M: np.ndarray
    chi2_min: float
    delta_chi2: np.ndarray
    P_2d: np.ndarray
    P_Om: np.ndarray
    P_M: np.ndarray


def grid_posterior_flat_lcdm(z_hd, z_hel, m_obs, L_chol, Om_grid, M_grid):
    """Evaluate the posterior at every grid point and marginalise it."""
    chi2 = np.empty((len(Om_grid), len(M_grid)))
    for i, Om in enumerate(Om_grid):
        # M_script only adds a constant, so one distance calculation serves a whole row.
        r_base = m_obs - cosmo.m_model_flat_lcdm(z_hd, z_hel, Om, M_script=0.0)
        residuals = r_base[:, None] - M_grid[None, :]
        whitened = solve_triangular(L_chol, residuals, lower=True, check_finite=False)
        chi2[i] = np.sum(whitened ** 2, axis=0)

    # exp(-chi2/2) is about 1e-305 here, almost too small for a computer to store,
    # so subtract the minimum first. That only rescales the posterior.
    delta_chi2 = chi2 - chi2.min()
    P_2d = np.exp(-0.5 * delta_chi2)
    dOm, dM = Om_grid[1] - Om_grid[0], M_grid[1] - M_grid[0]
    P_2d /= P_2d.sum() * dOm * dM
    return GridPosterior(
        Om=Om_grid, M=M_grid, chi2_min=float(chi2.min()), delta_chi2=delta_chi2, P_2d=P_2d,
        P_Om=P_2d.sum(axis=1) * dM,
        P_M=P_2d.sum(axis=0) * dOm,
    )


def summarise(x, p):
    """Mean, standard deviation and 16/50/84 percentiles of a 1D probability curve."""
    weights = p / p.sum()
    mean = float(np.sum(x * weights))
    std = float(np.sqrt(np.sum((x - mean) ** 2 * weights)))
    cdf = cumulative_trapezoid(p, x, initial=0.0)
    percentiles = np.interp([0.1587, 0.50, 0.8413], cdf / cdf[-1], x)
    return mean, std, percentiles


def bin_residuals(z, residuals, cov, edges):
    """Average residuals in redshift bins. Returns arrays of (mean z, mean residual, error).

    The errors include the correlations inside each bin. Empty bins are left out.
    """
    bin_number = np.digitize(z, edges)
    bin_number[z == edges[-1]] -= 1  # a point exactly on the last edge belongs to the last bin
    rows = []
    for b in range(1, len(edges)):  # np.digitize counts the bins from 1, not 0
        inside = bin_number == b
        if inside.any():
            weights = 1.0 / np.diag(cov)[inside]
            weights /= weights.sum()
            variance = weights @ cov[np.ix_(inside, inside)] @ weights
            rows.append((weights @ z[inside], weights @ residuals[inside], np.sqrt(variance)))
    return np.array(rows).T


def run_metropolis_hastings(log_post_fn, theta_init, step_scales, n_steps, seed=42):
    """Sample a posterior with a random walk. Returns (chain, fraction of moves accepted).

    The chain has one row per step and still includes the early steps before it settles.
    """
    rng = np.random.default_rng(seed)
    theta = np.array(theta_init, dtype=float)
    log_post = log_post_fn(theta)
    if not np.isfinite(log_post):
        raise ValueError(f"The starting point {theta_init} is outside the prior")

    chain = np.empty((n_steps, theta.size))
    n_accept = 0
    for t in range(n_steps):
        proposal = theta + rng.normal(0.0, step_scales, size=theta.size)
        log_post_new = log_post_fn(proposal)
        # Accept every better point, and a worse one with probability P_new / P_old.
        if np.isfinite(log_post_new) and np.log(rng.random()) < log_post_new - log_post:
            theta, log_post = proposal, log_post_new
            n_accept += 1
        chain[t] = theta  # after a rejection, the current point is counted again
    return chain, n_accept / n_steps
