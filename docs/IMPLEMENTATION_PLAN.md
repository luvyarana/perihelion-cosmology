# Implementation plan

**Project:** Measuring Dark Energy with Type Ia Supernovae (Perihelion PS-03)
**Deadline:** 4 January 2027. **Plan written:** 30 December 2026.
**Status:** complete on 31 December 2026. All 20 checkmarks pass, and all 35 book chapters and the appendix are written. The four notebooks and all 62 tests were re-run from an empty copy.

Physics, formulas, data rules and the common-bugs table are in [PROJECT_BRIEF.md](../PROJECT_BRIEF.md). This file covers the order of work, the checks and the time.

## 1. The plan in one page

| Day | Stage | Finished when | Your time |
|---|---|---|---|
| Wed 30 Dec | Approve the plan. Download and validate the data | All data checks in section 4.1 pass | 30 min |
| Thu 31 Dec | **Week 1:** distances and Hubble diagram | Checkmarks 1–5 | 2.5–3 h |
| Fri 1 Jan | **Week 2:** correlated likelihood and exact grid | Checkmarks 6–10 | 2.5–3 h |
| Sat 2 Jan | **Week 3:** MCMC | Checkmarks 11–15 | 2–2.5 h |
| Sun 3 Jan | **Week 4:** free w and model comparison, then a clean re-run of everything | Checkmarks 16–20 | 3 h |
| Mon 4 Jan | Submit the link to one public GitHub repository. Fixes only, no new work | Submitted | 1 h |

- **Your time** is for reading, running the notebook, asking questions and the reflections. It is an estimate.
- **Build time** is for code, tests, runs and theory chapters: roughly 30–45 minutes per stage, also an estimate. The schedule is set by how fast you can understand each stage, not by how fast it can be coded.
- **Scope:** all 20 organiser checkmarks come first. Extensions E1–E4 are out unless everything is done by the evening of 3 January.
- **A stage starts only when the previous stage's checkmarks pass**, except for the parallel work listed in section 3.

### If we fall behind

Cut in this order, and never cut a checkmark:

1. Extensions E1–E4 (already out).
2. Optional extras, such as timing the slow `quad` loop.
3. Worked examples and practice questions in the theory book. They can be added after 4 January.
4. Figure polish beyond readable labels, units and legends.

If Week 2 is not passing by the end of 1 January, 2 January goes to fixing it. Weeks 3 and 4 both depend on it.

## 2. How the pieces fit

```text
perihelion_cosmology/
  README.md                 how to set up and run everything
  PROJECT_BRIEF.md
  requirements.txt          exact package versions
  data/raw/                 the two official files, read-only, not in Git
  data/checksums.txt        fingerprints of those files
  data_loader.py            load, validate, filter
  cosmology.py              E(z), distances, magnitudes (both models)
  inference.py              chi2, priors, posteriors, Metropolis-Hastings
  tests/                    automated checks
  notebooks/                week1 to week4, one per stage
  results/                  saved .npz files
  figures/                  saved plots
  docs/IMPLEMENTATION_PLAN.md
```

**Why functions live in `.py` files:** the notebooks and the tests then use the same code. If the organisers want a single notebook, the four can be joined at the end.

**To send a clean copy,** commit everything, then run `git archive -o ../perihelion_cosmology.zip HEAD` in the project folder. The zip leaves out `.venv/` and the data, and `README.md` explains how to get both.

**Tests use Python's built-in `unittest`.** `pytest` is not on the approved package list, and this project does not need it.

### The theory book grows with the project

"From Zero to Dark Energy" is written during the build, in the style of the SPHEREx book. A stage is finished only when three things are done: the checkmarks pass, its chapters are written, and you can answer its questions.

Each stage ends with a chapter that walks through the real code line by line and explains the real output. Numbers in those chapters come from our own runs. Organiser targets are labelled as targets.

| Written during | Part of the book | Chapters |
|---|---|---|
| Week 1 | I. Mathematics you need | 1 Numbers and powers · 2 Algebra and functions · 3 Logarithms · 4 Graphs and slopes · 5 Integrals and how computers do them |
| Week 1 | II. The expanding universe | 6 Light and redshift · 7 Brightness and magnitudes · 8 Type Ia supernovae · 9 Expansion · 10 What the universe is made of · 11 Cosmic distances · 12 Why H0 hides |
| Week 1 | III. Python from zero | 13 Python basics · 14 NumPy · 15 pandas and the Pantheon+ files · 16 Week 1 code and output |
| Week 2 | IV. Learning from noisy data | 17 Probability and the bell curve · 18 Covariance · 19 Matrices and Cholesky · 20 Chi-square and likelihood · 21 Bayes, priors and marginalising · 22 Finding the best fit · 23 Grids and contours · 24 Week 2 code and output |
| Week 3 | V. Sampling with random walks | 25 Monte Carlo · 26 Metropolis–Hastings · 27 Tuning, burn-in and autocorrelation · 28 How emcee works · 29 Reading trace and corner plots · 30 Week 3 code and output |
| Week 4 | VI. Is dark energy constant? | 31 The number w · 32 Acceleration and q0 · 33 Comparing models fairly · 34 Week 4 code and output · 35 What we found and what we cannot claim |
| 3 January | Appendix | Symbols, glossary, function index, viva questions with answers |

## 3. What can run in parallel

| Work | Can run alongside | Why it is safe |
|---|---|---|
| Data loader | Distance functions | The Om = 1 and astropy tests need only a list of redshifts, not the catalogue |
| Metropolis–Hastings code | All of Week 2 | It is first tested on a simple 2D bell curve with a known answer |
| wCDM distance functions and their tests | Weeks 2 and 3 | They depend only on Week 1 |
| Full-covariance fit, diagonal-only fit, posterior grid | Each other | They read the same fixed inputs and share no results |
| Three step-size tuning runs | Each other | Separate chains, each with its own random generator. Safe, but it saves no time (measured, see below) |
| Our Metropolis–Hastings production run | The emcee run | Independent samplers of the same posterior. Safe, but it saves no time (measured, see below) |
| Theory chapters on general ideas | The code of the same stage | Only the "code and output" chapter must wait for results |

**What must stay in order**

1. Validated data → distance model → likelihood → grid → chains → model comparison.
2. One Metropolis–Hastings chain cannot be split up, because each step starts from the last one.
3. The Week 2 grid must be finished before we trust any chain, because it is the answer key.
4. The final re-run happens last, from a fresh kernel, top to bottom.

**Limits so that speed does not cost correctness**

- At most four heavy processes at once, each limited to one linear-algebra thread. Otherwise they compete for the same cores.
- No multiprocessing pool inside emcee. One evaluation should take under 1–2 ms, while the Cholesky matrix is about 20 MB, so sending work between processes could cost more than it saves.
- Speed checks run alone, never while other work is running.
- **Measured in Week 3:** chains run side by side finish no sooner on this Mac. Every evaluation reads a 20 MB matrix from memory, so the chains slow each other down. The notebooks run them one after another.

## 4. Week 1: distances and the Hubble diagram

### 4.1 Implementation tasks

**Data (needs your approval to download)**

1. Download `Pantheon+SH0ES.dat` (expected 579,283 bytes) and `Pantheon+SH0ES_STAT+SYS.cov` (expected 33,284,960 bytes) from the official GitHub repository into `data/raw/`.
2. Check each file against the fingerprint GitHub publishes for it, save our own SHA-256 fingerprints, then make both files read-only.
3. Write `data_loader.py`:

| Function | Job |
|---|---|
| `load_catalogue(path)` | Read the table without changing it |
| `validate_catalogue(df)` | 1,701 rows, 47 columns, needed columns present and finite |
| `load_covariance(path)` | Read the header, check it says 1701, reshape the rest to 1701 × 1701 |
| `validate_covariance(C)` | 2,893,401 numbers, all finite, positive diagonal, symmetric to about 3e-8 |
| `select_hubble_flow(df, C)` | Apply only `zHD > 0.01`; return the mask, the 1,590 rows and the matching covariance |

4. Write the automated data tests and report every result.

**Physics**

5. `E_flat_lcdm(z, Om)`
6. `dL_tilde_flat_lcdm(z_hd, z_hel, Om)` on a fixed 4,000-point grid
7. `mu_flat_lcdm(...)` and `m_model_flat_lcdm(...)`
8. Astropy comparison and speed benchmark
9. Two-panel Hubble diagram with residuals
10. Theory chapters 1–16, and your Week 1 reflection

### 4.2 Dependencies

- Your approval of this plan and of the 34 MB download.
- The Python environment, which is ready.
- Task 9 needs both the data and the physics functions. Everything else can overlap.

### 4.3 Estimated time

Build: 30–45 min. You: 2.5–3 h, since this stage has the most chapters. Compute: seconds. The organisers allow about 5 h for a student coding it alone.

### 4.4 Scientific concepts you must understand

- Why a bigger magnitude means a fainter, more distant supernova
- What redshift measures, and why there are two (`zHD` for the integral, `zHEL` for the prefactor)
- What E(z) and Om mean, and why the distance is an integral
- Why `M_script` mixes the supernova's true brightness with H0, so this project cannot measure H0

### 4.5 Tests and validation criteria

| # | Checkmark | Pass when |
|---|---|---|
| 1 | Data | 1,701 rows × 47 columns; exactly 1,590 rows after the cut |
| 2 | Exact formula at Om = 1 | Largest difference below 1e-5 (about 1.5e-7 expected) |
| 3 | Astropy, H0 = 70 and Om = 0.3 | Largest difference below 1e-4 mag (about 4e-6 expected) |
| 4 | Speed | Under 1 ms for all 1,590 supernovae |
| 5 | Hubble diagram | Both panels drawn; curves for Om = 1.0, 0.3 and 0.05; reflection written |

Extra data tests: row order is unchanged, the mask has 1,701 entries of which 1,590 are true, repeat observations are kept, the 10 calibrators above the cut are still there, and the raw files are unchanged after loading.

### 4.6 Expected deliverables

`data_loader.py`, `cosmology.py`, their tests, `week1.ipynb`, `figures/week1_hubble.png`, a data validation report, chapters 1–16, your reflection.

### 4.7 Potential failure points

| Risk | Sign | Response |
|---|---|---|
| Incomplete download | Size or fingerprint differs | Delete our copy and download again |
| Calibrators dropped | 1,580 rows instead of 1,590 | Use only the `zHD` cut |
| Redshifts swapped | Small mismatch that grows at low redshift | `zHD` in the integral, `zHEL` in front |
| Unfair astropy test | Difference above 1e-4 mag | Pass `z_hd` for both redshifts in this test only |
| Slow model | Over 1 ms | Integrate once on the grid, then look values up |

## 5. Week 2: correlated likelihood and exact grid

### 5.1 Implementation tasks

1. Take the filtered covariance from `data_loader.py` and make it exactly symmetric with `0.5*(C + C.T)`.
2. Factorise it once with Cholesky.
3. Write `chi2_correlated` using a triangular solve.
4. Write `log_prior_`, `log_likelihood_` and `log_posterior_flat_lcdm`.
5. Find the best fit with Nelder–Mead, starting at [0.30, 23.81].
6. Repeat the fit with diagonal errors only, from `sqrt(diag(C))`.
7. Compute the 200 × 200 posterior grid and marginalise it.
8. Draw the contour figure and save `week2_grid_posterior.npz`.
9. Theory chapters 17–24, and your Week 2 reflection.

### 5.2 Dependencies

- Week 1 checkmarks 1–4.
- Tasks 5, 6 and 7 all need task 4. After that they can run side by side.

### 5.3 Estimated time

Build: 30–45 min. You: 2.5–3 h. Compute: about 1–4 s for the grid. Organisers' figure: 4–4.5 h.

### 5.4 Scientific concepts you must understand

- Why errors on different supernovae are linked, and what the covariance matrix stores
- What chi-square measures, and why Cholesky avoids inverting the matrix
- Prior, likelihood and posterior, in one sentence each
- Why marginalising over `M_script` gives ±0.018, while fixing it gives a misleading ±0.010

### 5.5 Tests and validation criteria

| # | Checkmark | Pass when |
|---|---|---|
| 6 | Covariance | 1590 × 1590, Cholesky succeeds, median sigma about 0.154, correlation with the catalogue's errors above 0.98 |
| 7 | Chi-square | About 1418.02 at (0.30, 23.81); matches a direct solve to 1e-10; under 1–2 ms |
| 8 | Best fits | Full: Om 0.330–0.335, M 23.80–23.82, chi2 1400–1405. Diagonal only: Om about 0.350 |
| 9 | Grid | Om = 0.332 ± 0.018, M = 23.807 ± 0.007, and the grid minimum matches the best fit |
| 10 | Outputs | Contour figure, saved grid, reflection written |

Extra test: shuffling the residuals with seed 42 raises chi2 to about 1943. This shows that row order matters.

### 5.6 Expected deliverables

`inference.py` with tests, `week2.ipynb`, `figures/week2_posterior.png`, `results/week2_grid_posterior.npz`, chapters 17–24, your reflection.

### 5.7 Potential failure points

| Risk | Sign | Response |
|---|---|---|
| Rows and covariance out of step | chi2 around 1800–2470 | Filter both with the same saved mask |
| Wrong slicing | A 1D array of 1,590 numbers | Use `np.ix_(mask, mask)` |
| Missing factor of one half | Om error about 0.0129 | `ln L = -0.5 * chi2` |
| Numbers underflow to zero | Empty or NaN posterior | Subtract the minimum chi2 before `exp` |
| Axes swapped in the plot | Ellipse too steep and narrow | Transpose the grid for matplotlib |

## 6. Week 3: MCMC

### 6.1 Implementation tasks

1. Write `run_metropolis_hastings` by hand. Rejected steps are stored as repeats.
2. Test it on a 2D bell curve whose answer is known.
3. Run three tuning chains of 20,000 steps: too small, too large, tuned.
4. Run the production chain: 35,000 steps from the far point [0.15, 23.72], discarding the first 2,000.
5. Run emcee: 32 walkers, 500 burn-in steps, then 4,000 steps.
6. Check acceptance, autocorrelation time and effective sample size.
7. Draw the trace and corner plots with the Week 2 grid on top, and save `week3_lcdm_chain.npz`.
8. Theory chapters 25–30, and your Week 3 reflection.

### 6.2 Dependencies

- Tasks 1 and 2 need nothing from Week 2 and can be done early.
- Tasks 3–5 need the Week 2 posterior function. Task 7 needs the saved grid.

### 6.3 Estimated time

Build: 30–45 min. You: 2–2.5 h. Compute, from the organisers: tuning about 35 s in total, production 15–30 s, emcee 1–2 min. Organisers' figure: 4.5–5 h.

### 6.4 Scientific concepts you must understand

- Why a random walk with the right accept/reject rule visits places in proportion to their probability
- Why a rejected step must be counted again
- What burn-in, autocorrelation time and effective sample size mean
- Why emcee needs no hand tuning, and why its walkers are not independent chains

### 6.5 Tests and validation criteria

| # | Checkmark | Pass when |
|---|---|---|
| 11 | Hand-written sampler | Acceptance above 85%, below 5% and 25–45% for the three step sizes; production agrees with the grid to about 0.1 sigma |
| 12 | emcee run | Chain shape (4000, 32, 2); acceptance 0.45–0.80; no stuck walkers |
| 13 | Convergence | `get_autocorr_time()` succeeds with its checks on; about 25–35 steps; over 2,000 effective samples |
| 14 | Trace and corner plots | Traces are flat and well mixed; the corner plot lies on the grid contours |
| 15 | Outputs | Om = 0.332 ± 0.018, chain saved, reflection written |

### 6.6 Expected deliverables

The sampler and its tests, `week3.ipynb`, tuning, burn-in, trace and corner figures, `results/week3_lcdm_chain.npz`, chapters 25–30, your reflection.

### 6.7 Potential failure points

| Risk | Sign | Response |
|---|---|---|
| Rejected steps not stored | Posterior too wide or oddly shaped | Append the current point on every step |
| Chain too short | `AutocorrError` | Run longer; never silence the check |
| Corner contours too small | They do not match the grid | Set `levels=[0.6827, 0.9545]` |
| Walkers all start at the same point | emcee stops with an error | Add the small random spread from the spec |
| Results change on each run | Numbers differ between runs | Fix every seed and record it |

## 7. Week 4: free w and model comparison

### 7.1 Implementation tasks

1. Write `E_flat_wcdm`, returning NaN without warnings when E² is not positive.
2. Write `dL_tilde_flat_wcdm` and `m_model_flat_wcdm`.
3. Write the three-parameter prior, likelihood and posterior.
4. Find the best fit from [0.30, −1.0, 23.81]. The organisers allow 2,000 iterations, and 96 were enough.
5. Run emcee: 32 walkers, 1,000 burn-in steps, then 6,000 steps.
6. Turn every sample into q0 and find the fraction with no acceleration.
7. Compute Δchi2 and ΔBIC, and put the exact Bayes factor beside them.
8. Draw the three-panel comparison and fill in the results table.
9. Theory chapters 31–35 and the appendix. You write the 200–250 word synthesis.
10. Re-run all four notebooks from a fresh kernel, then run every test.

### 7.2 Dependencies

- Tasks 1 and 2 need only Week 1 and can be done early.
- Task 5 needs Week 3 checkmarks 11–13, so that we trust the sampling setup first.
- Task 7 needs the saved Week 2 and Week 3 files.

### 7.3 Estimated time

Build: 30–45 min. You: about 3 h, including the synthesis. Compute, from the organisers: 2–5 min. Organisers' figure: 4.5–4.75 h.

### 7.4 Scientific concepts you must understand

- What w means, and why w = −1 is Einstein's cosmological constant
- Why the universe accelerates when q0 is negative
- Why the model with more freedom always fits at least as well, and how BIC charges for that freedom
- Why "no evidence against w = −1" is different from "w is −1"

### 7.5 Tests and validation criteria

| # | Checkmark | Pass when |
|---|---|---|
| 16 | wCDM model | Equals ΛCDM at w = −1 to 1e-13 mag; matches matter-only at w = 0 to 1e-5; clean NaNs at Om = −0.5 |
| 17 | Best fit and sampling | Om about 0.288, w = −0.894 ± 0.003, chi2 = 1402.47 ± 0.01; acceptance 0.55–0.63; autocorrelation time 45–90 |
| 18 | Posterior | Om about 0.292, w about −0.901 (+0.143 / −0.161), M about 23.811; under 0.1% of samples with q0 ≥ 0; chain saved |
| 19 | Comparison | Δchi2 = −0.45 ± 0.01 and ΔBIC = +6.92 ± 0.02; three-panel figure drawn |
| 20 | Final results | Results table and synthesis complete |

### 7.6 Expected deliverables

The wCDM functions and tests, `week4.ipynb`, trace, corner and comparison figures, `results/week4_wcdm_chain.npz`, the results table, chapters 31–35 and the appendix, your synthesis.

### 7.7 Potential failure points

| Risk | Sign | Response |
|---|---|---|
| Sign error in the exponent | The w = −1 test fails | Use `3*(1+w)` |
| Optimiser stops early | wCDM chi2 larger than ΛCDM chi2, which is impossible | More iterations, or restart from the best point |
| ΔBIC reversed | About −6.92 | wCDM minus ΛCDM |
| Chain too short | Autocorrelation check fails | Extend past 6,000 steps |
| Overclaiming | "We proved w = −1" | Follow section 8 of the brief |

## 8. Rules for the whole project

1. **Never tune code to hit a target.** If a number is off, find the cause and write it down.
2. **Never edit, sort or de-duplicate the raw data.**
3. **Every random number has a recorded seed** (42 unless noted).
4. **You must be able to explain every reflection and the synthesis.**
5. **Before a stage closes, you answer its section "concepts you must understand" out loud.** A chapter gets rewritten if it did not help.

## 9. Still open

| Question | Who can answer | Needed by |
|---|---|---|
| Is 4 January confirmed? The public site still says 28 December | Perihelion project lead | Now |

## 10. What approval covers

Approving this plan starts Week 1: downloading the two official files (about 34 MB), then building `data_loader.py`, its tests and the distance model. You get the full data validation report before the Week 1 physics is built on top of it.
