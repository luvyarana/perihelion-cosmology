# Measuring Dark Energy with Type Ia Supernovae

Perihelion winter project PS-03 (Cosmology). It uses 1,590 supernova light curves from the public Pantheon+ catalogue to measure how much of the universe is matter and how much is dark energy.

**Result so far:** in a flat universe, matter is 0.332 ± 0.018 of the total, so dark energy is about two thirds. An exact grid, our own Metropolis–Hastings sampler and `emcee` all give this value. The published value for matter is 0.334 ± 0.018 (Brout et al. 2022).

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

This opens the notebooks in your browser. Run each one from top to bottom, in order, starting with `week1.ipynb`. The first two take seconds. `week3.ipynb` takes a few minutes, because it evaluates the model 239,000 times.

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
