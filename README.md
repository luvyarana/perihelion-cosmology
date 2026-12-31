# Measuring Dark Energy with Type Ia Supernovae

Perihelion winter project PS-03 (Cosmology). It uses 1,590 supernova light curves from the public Pantheon+ catalogue to answer two questions. How much of the universe is dark energy? And does dark energy stay constant while space grows?

## Results

| Flat universe | This project | Published (Brout et al. 2022) |
|---|---|---|
| Matter fraction, if dark energy is constant | 0.332 ± 0.018 | 0.334 ± 0.018 |
| The number *w*, if dark energy may change | −0.90 (+0.14 / −0.16) | −0.90 ± 0.14 |

- **About two thirds of the universe is dark energy.** An exact grid, our own Metropolis–Hastings sampler and `emcee` all agree on this.
- **The expansion is speeding up.** None of the 192,000 samples of the second model describes a universe without acceleration.
- **Constant dark energy fits well.** The number *w* says how dark energy thins out as space grows, and −1 means that it does not. That value lies inside our 68% range. Letting *w* vary improves chi-square by only 0.45, so ΔBIC = +6.92 and a Bayes factor of 6 to 1 favour the simpler model. This does not prove that *w* is exactly −1.

![Left: both models fit the supernovae. Middle: the matter fraction is four times less certain when w is free. Right: w = −1 lies inside the 68% range.](figures/week4_comparison.png)

The full results table and a short summary are at the end of [`notebooks/week4.ipynb`](notebooks/week4.ipynb).

## Set up

Run these commands from this folder. They are written for macOS and Linux. On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

**1. Install the packages.** You need Python 3.12 or newer.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**2. Download the two official data files** (34 MB) into `data/raw/`.

```bash
BASE='https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/82af1443540fa9e046c317545c9b93cbbad573f8/Pantheon%2B_Data/4_DISTANCES_AND_COVAR'
curl -fL --retry 5 --create-dirs -o 'data/raw/Pantheon+SH0ES.dat' "$BASE/Pantheon%2BSH0ES.dat"
curl -fL --retry 5 --create-dirs -C - -o 'data/raw/Pantheon+SH0ES_STAT+SYS.cov' "$BASE/Pantheon%2BSH0ES_STAT%2BSYS.cov"
```

You can also download them in a browser from [this folder](https://github.com/PantheonPlusSH0ES/DataRelease/tree/82af1443540fa9e046c317545c9b93cbbad573f8/Pantheon%2B_Data/4_DISTANCES_AND_COVAR). Use this exact version, because the code refuses any other.

**3. Check the data.** This should end with `ALL DATA CHECKS PASSED`.

```bash
.venv/bin/python data_loader.py
```

If it reports the wrong number of bytes, the download was cut short. Run step 2 again and the big file continues where it stopped.

## Run

The tests take a few seconds:

```bash
.venv/bin/python -m unittest discover tests
```

This opens the notebooks in your browser. Run each one from top to bottom, in order, starting with `week1.ipynb`. The first two take seconds. `week3.ipynb` and `week4.ipynb` take two to three minutes each, because they evaluate the model more than 200,000 times.

```bash
.venv/bin/python -m notebook notebooks
```

## What is where

| Path | Job |
|---|---|
| `data_loader.py` | Reads and checks the data, then keeps the light curves with redshift above 0.01 |
| `cosmology.py` | Predicts how bright a supernova should look |
| `inference.py` | Compares the prediction with the data: chi-square, best fit, posterior and our MCMC sampler |
| `notebooks/` | One notebook per week, with results and explanations |
| `figures/`, `results/` | What the notebooks save |
| `tests/` | Automatic checks of the three `.py` files |
| `PROJECT_BRIEF.md` | The physics, the data rules and the target numbers |
| `docs/IMPLEMENTATION_PLAN.md` | The order of work and the checks for each week |
