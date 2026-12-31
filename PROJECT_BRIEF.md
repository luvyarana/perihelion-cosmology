# Project brief: Measuring Dark Energy with Type Ia Supernovae

This document is self-contained. It explains the whole project to someone with no prior context.

## 1. Status

- **Programme:** Perihelion, a winter project initiative run by Equinox (Astronomy Club, IIT Guwahati) and APC (Astronomy & Particle Physics Club, IIT Patna). This is problem statement PS-03, Cosmology.
- **Deadline:** 4 January 2027, as told by the participant. The public website still says 28 December.
- **State on 31 December 2026:** **all four weeks are complete, and checkmarks 1 to 20 pass.** The official data is downloaded and verified. `data_loader.py`, `cosmology.py` and `inference.py` pass all 62 tests. The four notebooks, their figures and the three files in `results/` are made. **Main results:** with constant dark energy, Om = 0.332 ± 0.018 (full covariance; exact grid, our own sampler and `emcee` agree). With w free, w = −0.90 (+0.14 / −0.16), and ΔBIC = +6.92 favours constant dark energy.
- **Submission:** a link to one public GitHub repository.
- **Source of the target numbers:** every "target" below comes from the organisers' documents. We have reproduced the Week 1 ones: 1,701 rows, 47 columns, 1,590 rows with zHD > 0.01, maximum redshift 2.26137, a largest difference of 1.4e-7 from the exact all-matter formula, 4.6e-6 mag from astropy, and about 0.06 ms per evaluation. We have also reproduced the Week 2 ones: chi2 = 1418.02 at the test point, a best fit of Om = 0.3316 with chi2 = 1402.92, a diagonal-only fit of Om = 0.3505, and Om = 0.332 ± 0.018 from the grid. We have also reproduced the Week 3 ones: 97%, 1.3% and 34% of jumps accepted for the three step sizes, a long run within 0.03 sigma of the grid, and an `emcee` run with 72% accepted, τ ≈ 30, about 4,300 independent samples and Om = 0.332 ± 0.018. We have also reproduced the Week 4 ones: a best fit of Om = 0.2884, w = −0.894 and chi2 = 1402.47, an `emcee` run with 59% accepted and τ between 59 and 82, w = −0.898 (+0.141 / −0.163), Δchi2 = −0.45 and ΔBIC = +6.92.

## 2. The problem in plain words

Type Ia supernovae all explode with nearly the same true brightness, so how dim one looks tells us how far away it is. Its redshift tells us how much the universe has stretched since the light left. Comparing the two over many supernovae reveals the expansion history, and so what the universe is made of.

The project answers two questions using the public Pantheon+ catalogue:

1. **Parameter estimation:** in a flat universe, what fraction is matter (Ωm) and what fraction is dark energy (1 − Ωm)?
2. **Model comparison:** is dark energy a plain cosmological constant (w = −1), or do the data justify letting w vary?

**Expected answer:** about 33% matter and 67% dark energy, and no significant evidence that w differs from −1. The second result is a *null result*, and it is the correct outcome. It does not prove w is exactly −1.

**The hard part is statistical.** Measurement errors are correlated between supernovae (shared telescopes, shared calibration, repeat observations). Ignoring this moves Ωm from 0.332 to about 0.350, more than one full error bar. The full covariance matrix must be used.

## 3. Data

Source: GitHub repository `PantheonPlusSH0ES/DataRelease`, folder `Pantheon+_Data/4_DISTANCES_AND_COVAR/`.

| File | Size | Contents |
|---|---|---|
| `Pantheon+SH0ES.dat` | 0.6 MB | Whitespace-separated table, 1,701 rows × 47 columns |
| `Pantheon+SH0ES_STAT+SYS.cov` | 33 MB | First line is the integer 1701, then 2,893,401 numbers: a flattened 1701 × 1701 covariance matrix |

The 1,701 rows are light curves. The published count is 1,550 distinct supernovae, but the file itself has 1,543 distinct names (`CID`), so 158 rows repeat a name. We do not know the reason for the difference. It does not affect the analysis, because rows are never merged.

Columns used:

| Column | Meaning | Use |
|---|---|---|
| `zHD` | Redshift in the CMB frame, corrected for local motion | Upper limit of the distance integral |
| `zHEL` | Redshift in the Sun's frame | The (1 + zHEL) prefactor only |
| `m_b_corr` | Standardised apparent magnitude | The observed data |
| `m_b_corr_err_DIAG` | Diagonal error | **Drawing error bars only, never fitting** |

Data rules:

- Keep rows with `zHD > 0.01`. This must leave **1,590** rows. Do not also drop the 10 calibrator rows above that cut (that would give 1,580).
- Never sort, reorder or de-duplicate the rows. Row order must match the covariance matrix.
- Save the boolean mask and slice the covariance with `C_full[np.ix_(mask, mask)]`.

**Known problem in the official files:** the catalogue and the covariance list some rows that share a redshift in different orders. This affects 62 of our 1,590 rows (80 of all 1,701). It was reported publicly on 17 December 2026 and is still open: [issue 17](https://github.com/PantheonPlusSH0ES/DataRelease/issues/17).

- We keep the released order, because the organisers' target numbers come from it.
- We checked the effect once, outside the project code. With every row paired correctly, Om = 0.333 ± 0.018 instead of 0.332 ± 0.018, and the best chi2 is 1394.47 instead of 1402.92. With w free, w is −0.87 instead of −0.90, a fifth of its error, and ΔBIC is +6.56 instead of +6.92. The conclusions are the same.
- The pairing rule: `m_b_corr_err_DIAG` squared equals the variance of its covariance row plus the square of a statistical error with four decimals. It holds for every row with a unique redshift, and it leaves exactly one valid pairing for the others.

## 4. Physics and formulas

Constants: c = 299792.458 km/s. Radiation is ignored. The universe is assumed spatially flat.

**Expansion rate**

- Flat ΛCDM: `E(z) = sqrt(Om*(1+z)^3 + (1-Om))`
- Flat wCDM: `E(z) = sqrt(Om*(1+z)^3 + (1-Om)*(1+z)^(3*(1+w)))`

**Dimensionless luminosity distance**

`dL_tilde = (1 + zHEL) * integral from 0 to zHD of dz'/E(z')`

**Predicted magnitude**

`m_model = 5*log10(dL_tilde) + M_script`, where `M_script = M_B + 5*log10(c/H0) + 25 ≈ 23.81`

**Degeneracy:** supernovae alone cannot separate the absolute magnitude M_B from the Hubble constant H0. They only appear combined inside `M_script`, which is fitted as a nuisance parameter. This project therefore does **not** measure H0.

**Distance modulus (validation only):** `mu = 5*log10(dL in Mpc) + 25`, with `dL = (c/H0)*dL_tilde`

**Likelihood:** with residuals `r = m_obs - m_model` and covariance `C`:

- `chi2 = r^T C^-1 r` and `ln L = -0.5 * chi2`
- Factorise once: `C = L L^T` (Cholesky). For each evaluation solve `L u = r`, then `chi2 = u·u`.

**Flat priors:** 0 ≤ Om ≤ 1, 23.0 ≤ M_script ≤ 24.5, and for wCDM −3 ≤ w ≤ 0. Outside the box the log-posterior is −inf.

**Acceleration today:** `q0 = 0.5 + 1.5*w*(1-Om)`. The universe is accelerating if q0 < 0, i.e. `w < -1/(3*(1-Om))`.

**Model comparison:** `BIC = chi2_min + k*ln(N)`, so `ΔBIC = (chi2_wCDM - chi2_LCDM) + (3-2)*ln(1590)`. The penalty ln(1590) is about 7.37. Positive ΔBIC favours ΛCDM.

## 5. Tools

Python 3.12 or newer, Jupyter, and `numpy scipy pandas matplotlib astropy emcee corner`. The organisers ask for 3.10+, but the exact NumPy and SciPy versions in `requirements.txt` need 3.12. This project uses Python 3.15.2. It runs on an ordinary laptop with no GPU. The organisers estimate under 10 minutes of total sampling time.

Restrictions stated in the spec: the Metropolis–Hastings sampler must be hand-written. `emcee` is used afterwards as the standard tool.

## 6. Work plan, functions and pass criteria

There are 20 organiser checkmarks, five per week. "Week" is just a stage name; the work can be done faster.

### Week 1: distance model and Hubble diagram

Build:

- `E_flat_lcdm(z, Om)`
- `dL_tilde_flat_lcdm(z_hd, z_hel, Om)`: evaluate 1/E on a fixed grid `np.linspace(0, 2.5, 4000)`, integrate with `cumulative_trapezoid(..., initial=0.0)`, look up with `np.interp`. Do not loop over `scipy.integrate.quad`; it is hundreds of times slower.
- `mu_flat_lcdm(z_hd, z_hel, Om, H0=70.0)`
- `m_model_flat_lcdm(z_hd, z_hel, Om, M_script=23.81)`

Pass when:

1. The catalogue loads as 1,701 rows and filters to 1,590.
2. With Om = 1, `dL_tilde` matches the exact formula `2*(1+zHEL)*(1 - 1/sqrt(1+zHD))` to better than 1e-5 (typically 1.5e-7).
3. `mu` matches `astropy.cosmology.FlatLambdaCDM(H0=70, Om0=0.3)` to better than 1e-4 mag. Pass `z_hd` for both redshifts here, because astropy takes only one.
4. One evaluation of all 1,590 supernovae takes under 1 ms.
5. A two-panel figure exists: Hubble diagram (log redshift axis) with model curves for Om = 1.0, 0.3 and 0.05, plus residuals relative to Om = 0.3. The Om = 1 model should be about 0.6 mag too bright near z = 1.

### Week 2: correlated likelihood, best fit, exact grid

Build:

- Load the covariance (`skiprows=1`), slice it, symmetrise with `0.5*(C + C.T)`, then factorise it **once** with `np.linalg.cholesky`. The organisers suggest SciPy's `cho_factor`. Both give the same lower triangle, but SciPy leaves stray numbers above the diagonal.
- `chi2_correlated(m_obs, m_model, L_chol)` using `solve_triangular(..., lower=True, check_finite=False)`
- `log_prior_flat_lcdm`, `log_likelihood_flat_lcdm`, `log_posterior_flat_lcdm(theta, z_hd, z_hel, m_obs, L_chol)`
- Best fit with `scipy.optimize.minimize` (Nelder–Mead, start at [0.30, 23.81], xatol = fatol = 1e-6)
- A comparison fit using only `sigma_diag = sqrt(diag(C_hf))`
- An exact 200 × 200 posterior grid: Om in [0.25, 0.42], M_script in [23.76, 23.87]. Subtract the minimum chi2 before exponentiating.

Pass when:

1. `C_hf` is 1590 × 1590, positive-definite, with median `sigma_diag` ≈ 0.154. Its correlation with `m_b_corr_err_DIAG` exceeds 0.98.
2. chi2 at (0.30, 23.81) ≈ 1418.02, matches a direct `np.linalg.solve` to 1e-10, and a full evaluation takes under 1–2 ms.
3. Full-covariance best fit: Om ≈ 0.332, M_script ≈ 23.807, chi2 ≈ 1402.9 (about 0.883 per degree of freedom). Diagonal-only fit: Om ≈ 0.350, chi2 ≈ 1326.
4. Marginalised grid: Om = 0.332 ± 0.018 (percentiles 0.314 / 0.332 / 0.350) and M_script = 23.807 ± 0.007. Published value: 0.334 ± 0.018 (Brout et al. 2022).
5. A two-panel figure exists (2D contours at Δchi2 = 2.30 and 6.18, plus the 1D Om posterior), the grid is saved to `week2_grid_posterior.npz`, and the reflection is written.

Extra test: shuffling the residuals (seed 42) should raise chi2 from about 1418 to about 1943, which shows that row order matters.

### Week 3: MCMC

Build:

- `run_metropolis_hastings(log_post_fn, theta_init, step_scales, n_steps, seed=42)` returning the chain and acceptance rate. Rejected steps must be recorded as repeats.
- Tuning experiment: three chains of 20,000 steps from [0.30, 23.81].

| Step sizes [Om, M_script] | Expected acceptance | Expected autocorrelation time τ |
|---|---|---|
| [0.0005, 0.0002] too small | above 85% (≈97%) | much larger than 500 |
| [0.15, 0.08] too large | below 5% | about 80–120 |
| [0.02, 0.0075] tuned | 25–45% (≈35%) | about 15–35 |

- Production chain: 35,000 steps starting deliberately far away at [0.15, 23.72]; discard the first 2,000.
- `emcee`: 32 walkers, 500 burn-in steps, `sampler.reset()`, then 4,000 production steps.

Pass when:

1. The hand-written sampler shows both failure modes, tunes correctly, and matches the Week 2 grid within about 0.1σ.
2. `emcee` acceptance lies in 0.45–0.80 (typically 0.72) with no stuck walkers.
3. `get_autocorr_time()` succeeds without `quiet=True` or `tol=0` (τ ≈ 25–35, more than 2,000 effective samples).
4. Trace plots look stationary, and the corner plot lies on top of the Week 2 grid contours.
5. The chain is saved to `week3_lcdm_chain.npz` and the reflection is written.

### Week 4: free w and model comparison

Build:

- `E_flat_wcdm(z, Om, w)`, returning NaN without warnings when E² ≤ 0
- `dL_tilde_flat_wcdm`, `m_model_flat_wcdm`, and prior, likelihood and posterior for `theta = (Om, w, M_script)`
- 3D best fit starting at [0.30, −1.0, 23.81]. The organisers suggest `maxiter=2000`, but the search needs only 96 steps, so SciPy's default limit is enough
- `emcee`: 32 walkers, 1,000 burn-in, 6,000 production steps (4,000 is marginal)

Pass when:

1. wCDM equals ΛCDM at w = −1 to 1e-13 mag, matches the matter-only formula at w = 0 to 1e-5, and returns clean NaNs at Om = −0.5.
2. Best fit: Om ≈ 0.288, w ≈ −0.894, M_script ≈ 23.811, chi2 ≈ 1402.47. Acceptance is 0.55–0.63, and τ is 45–90.
3. Posterior: Om = 0.292 (+0.064 / −0.078), w = −0.901 (+0.143 / −0.161), M_script = 23.811 ± 0.009. Almost no samples have q0 ≥ 0. The chain is saved to `week4_wcdm_chain.npz`. Published value: w = −0.90 ± 0.14.
4. Δchi2 ≈ −0.45 and **ΔBIC ≈ +6.92**, shown with the three-panel comparison figure.
5. The final results table and written synthesis are complete.

## 7. Final deliverables

1. Clean, runnable notebook(s) that pass all 20 checkmarks.
2. Figures:
   - Week 1: Hubble diagram with residuals
   - Week 2: 2D contours with the 1D Om posterior
   - Week 3: trace plots and corner plot with grid overlay (plus the step-size and burn-in plots)
   - Week 4: 3D trace plots, 3D corner plot, and a three-panel comparison (binned residuals, Om posteriors for both models, w posterior with w = −1 and q0 = 0 marked)
3. Results table comparing ΛCDM and wCDM: best fit, median with 16th/84th percentiles, chi2 and chi2/dof (dof 1,588 and 1,587), Δchi2, ΔBIC.
4. A 200–250 word synthesis covering:
   - evidence for cosmic acceleration and the matter / dark energy split
   - why the full covariance matters
   - the row-order mix-up in the official files, and why it does not change the conclusion (section 3)
   - how the code was validated
   - an honest reading of the null result
   - why the correlation between Om and M_script flips from about +0.84 (ΛCDM) to −0.46 (wCDM)
5. Short reflections (3–4 sentences each) for Weeks 1–3:
   - **Week 1:** why a larger magnitude means farther away; what changing M_script does to the plot; why no choice of M_script rescues the Om = 1 model.
   - **Week 2:** why the Om–M_script ellipse tilts upward; why fixing M_script understates the error (0.010 instead of 0.018); why grids become impractical in more dimensions.
   - **Week 3:** why `emcee` needs no manual tuning; why the Gelman–Rubin statistic is invalid across walkers of one `emcee` run; why the sampling error is negligible.

## 8. Interpretation rules

- Do not claim that w = −1 is proven. Say that supernovae alone show no significant evidence against it.
- ΔBIC ≈ +6.9 counts as "strong" preference for ΛCDM on the BIC scale. The exact Bayes factor with this prior is milder, about 6 to 1. Report both honestly.
- chi2 per degree of freedom of 0.883 is lower than expected. The likely reason is conservative error estimates in the catalogue, not a bug.
- Binned residual points are correlated with each other, so neighbouring bins moving together is not independent evidence.
- Do not tune the code to hit the target numbers. If a result differs, find the cause.

## 9. Common bugs and their symptoms

| Symptom | Cause |
|---|---|
| Cannot reshape array of size 2,893,402 | Header line not skipped in the `.cov` file |
| Covariance slice is 1D, shape (1590,) | Used `C[mask, mask]` instead of `np.ix_` |
| chi2 around 1800–2470 | Rows reordered or dropped, so they no longer match the covariance |
| chi2 about 1411 instead of 1418 | Catalogue sorted by `zHD`. The file is already in that order, but sorting it again can swap rows that share a redshift |
| Om ≈ 0.350 | Only diagonal errors used |
| Om error ≈ 0.0129 | Missing the factor 0.5 in the log-likelihood |
| Om error ≈ 0.010 | Fixed M_script instead of marginalising over it |
| Contour ellipse too steep and narrow | Missing `.T` in matplotlib `contour` / `contourf` |
| Corner contours too small | Missing `levels=[0.6827, 0.9545]` |
| Grid curve looks flat on the corner histogram | Missing `hist_kwargs={"density": True}` |
| `AutocorrError` | Chain too short; run longer, do not silence it |
| w = −1 test fails | Sign error: the exponent must be `3*(1+w)` |
| ΔBIC ≈ −6.92 | Subtracted in the wrong order |
| wCDM chi2 larger than ΛCDM chi2 | Impossible for nested models; the optimiser has not converged |

Also avoid naming a residual array `w` in Week 4, because `w` is the dark-energy parameter there. `np.savez` overwrites the whole file, so save all keys together.

## 10. Optional extensions (not in scope unless requested)

- **E1:** add Cepheid calibrators (1,657 rows) to measure H0, expected near 73.5 ± 1.1 km/s/Mpc
- **E2:** dark energy that changes with time (w0–wa) and spatial curvature
- **E3:** combine with DESI DR2 baryon acoustic oscillation data
- **E4:** faster pipeline using JAX/NumPyro or a neural emulator

The organisers' folder has no detailed instructions for these yet.

## 11. Open questions

1. **The participant's background** in Bayesian statistics and MCMC, which decides how much explanation is needed.
2. **Scope:** core project only is assumed.

Working assumptions: one notebook per stage (they can be joined into one), its own Python environment, fixed random seeds, and nothing published without the participant's approval.

## 12. References

- Problem statement: https://equinox-iitg.github.io/Website/perihelion_ps/cosmology.pdf
- Detailed modules (I–IV and handbook): https://drive.google.com/drive/folders/1fDZZ-AKJdGe4VHCJp_NFVUD5YyW6y1dX
- Data: https://github.com/PantheonPlusSH0ES/DataRelease
- Brout et al. 2022, Pantheon+ cosmological constraints: arXiv:2202.04077
- Hogg 2000, distance measures in cosmology: arXiv:astro-ph/9905116
- Hogg, Bovy & Lang 2010, fitting a model to data: arXiv:1008.4686
- Hogg & Foreman-Mackey 2018, using MCMC: arXiv:1710.06068
- Liddle 2007, information criteria: arXiv:astro-ph/0701113
