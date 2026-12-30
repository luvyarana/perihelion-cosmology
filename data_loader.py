"""Load, validate and filter the official Pantheon+ files.

Rules this module keeps:
- the raw files are only ever read
- the only cut is zHD > 0.01; calibrators are never removed separately
- rows are never sorted, and repeat observations are never merged

Run `python data_loader.py` to print the full validation report.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
CATALOGUE_PATH = RAW_DIR / "Pantheon+SH0ES.dat"
COVARIANCE_PATH = RAW_DIR / "Pantheon+SH0ES_STAT+SYS.cov"
CHECKSUMS_PATH = PROJECT_DIR / "data" / "checksums.txt"

EXPECTED_BYTES = {CATALOGUE_PATH.name: 579_283, COVARIANCE_PATH.name: 33_284_960}
N_ROWS = 1701
N_COLUMNS = 47
N_SELECTED = 1590
N_CALIBRATORS_ABOVE_CUT = 10
Z_MIN = 0.01
NEEDED_COLUMNS = ["zHD", "zHEL", "m_b_corr", "m_b_corr_err_DIAG", "IS_CALIBRATOR"]


class DataValidationError(ValueError):
    """The data is not what the official release should contain."""


def _require(condition, message):
    # Not `assert`: Python skips asserts when it runs with the -O flag.
    if not condition:
        raise DataValidationError(message)


@dataclass(frozen=True)
class HubbleFlow:
    """The supernovae used in the fits, in their original file order."""

    mask: np.ndarray   # True for each of the 1,701 rows that is kept
    table: pd.DataFrame
    z_hd: np.ndarray
    z_hel: np.ndarray
    m_obs: np.ndarray
    cov: np.ndarray    # rows and columns cut with the same mask


def verify_raw_files():
    """Check each raw file's size and SHA-256 fingerprint."""
    recorded = {}
    for line in CHECKSUMS_PATH.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        recorded[name] = digest
    sizes = {}
    for path in (CATALOGUE_PATH, COVARIANCE_PATH):
        _require(path.is_file(), f"Missing file: {path}. README.md says how to download it.")
        size = path.stat().st_size
        _require(size == EXPECTED_BYTES[path.name],
                 f"{path.name} has {size} bytes, expected {EXPECTED_BYTES[path.name]}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        _require(digest == recorded[path.name], f"{path.name} has changed since download")
        sizes[path.name] = size
    return sizes


def load_catalogue(path=CATALOGUE_PATH):
    """Read the catalogue exactly as published."""
    # Some supernova names look like numbers, so CID must stay text.
    return pd.read_csv(path, sep=r"\s+", dtype={"CID": str})


def validate_catalogue(df):
    """Check the catalogue's shape and the columns this project uses."""
    _require(df.shape == (N_ROWS, N_COLUMNS),
             f"Catalogue is {df.shape}, expected {(N_ROWS, N_COLUMNS)}")
    missing = [c for c in NEEDED_COLUMNS if c not in df.columns]
    _require(not missing, f"Catalogue is missing columns {missing}")
    _require(np.isfinite(df[NEEDED_COLUMNS].to_numpy(dtype=float)).all(),
             "A needed column holds a missing or infinite value")
    _require((df["zHD"] > 0).all() and (df["m_b_corr_err_DIAG"] > 0).all(),
             "Redshifts and errors must be positive")
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "distinct names": df["CID"].nunique(),
        "largest zHD": float(df["zHD"].max()),
    }


def load_covariance(path=COVARIANCE_PATH):
    """Read the covariance file: a header with the size, then size*size numbers."""
    with open(path) as file:
        size = int(file.readline())
        values = np.loadtxt(file)
    _require(values.size == size * size,
             f"Header says {size}, so {size * size} numbers were expected, got {values.size}")
    return values.reshape(size, size)


def validate_covariance(cov):
    """Check the full covariance matrix."""
    _require(cov.shape == (N_ROWS, N_ROWS),
             f"Covariance is {cov.shape}, expected {(N_ROWS, N_ROWS)}")
    _require(np.isfinite(cov).all(), "Covariance holds a missing or infinite value")
    _require((np.diag(cov) > 0).all(), "Every variance must be positive")
    largest = float(np.abs(cov - cov.T).max())
    _require(largest < 1e-7, f"Covariance is not symmetric, largest difference {largest:.1e}")
    return {
        "numbers": cov.size,
        "shape": cov.shape,
        "entries that differ from their mirror": int((cov != cov.T).sum()),
        "largest mirror difference": largest,
    }


def select_hubble_flow(df, cov):
    """Keep rows with zHD > 0.01, and cut the covariance with the same mask."""
    mask = (df["zHD"] > Z_MIN).to_numpy()
    table = df.loc[mask]
    return HubbleFlow(
        mask=mask,
        table=table,
        z_hd=table["zHD"].to_numpy(),
        z_hel=table["zHEL"].to_numpy(),
        m_obs=table["m_b_corr"].to_numpy(),
        cov=cov[np.ix_(mask, mask)],
    )


def validate_selection(cov, flow):
    """Check the cut kept the right rows, in order, matched to the covariance."""
    kept = np.flatnonzero(flow.mask)
    _require(flow.mask.size == N_ROWS and kept.size == N_SELECTED,
             f"Kept {kept.size} of {flow.mask.size} rows, expected {N_SELECTED} of {N_ROWS}")
    _require(np.array_equal(flow.table.index, kept), "Row order changed")
    _require(flow.cov.shape == (N_SELECTED, N_SELECTED), f"Cut covariance is {flow.cov.shape}")
    _require(np.array_equal(np.diag(flow.cov), np.diag(cov)[kept]),
             "Covariance rows do not match the kept rows")
    calibrators = int(flow.table["IS_CALIBRATOR"].sum())
    _require(calibrators == N_CALIBRATORS_ABOVE_CUT,
             f"{calibrators} calibrators above the cut, expected {N_CALIBRATORS_ABOVE_CUT}")
    # The two files describe the same supernovae, so their errors must rise and fall
    # together. This catches large reorderings, but not swaps between rows that share a
    # redshift. The official files already disagree about 62 such rows: see PROJECT_BRIEF.md.
    match = float(np.corrcoef(np.sqrt(np.diag(flow.cov)), flow.table["m_b_corr_err_DIAG"])[0, 1])
    _require(match > 0.98, f"Catalogue and covariance errors only correlate at {match:.3f}")
    return {
        "rows kept": kept.size,
        "rows removed": N_ROWS - kept.size,
        "calibrators kept": calibrators,
        "repeat observations kept": int(flow.table["CID"].duplicated().sum()),
        "error correlation between the files": match,
        "median error from the covariance": float(np.median(np.sqrt(np.diag(flow.cov)))),
    }


def load_hubble_flow():
    """Load and validate everything. Returns the data and the validation report."""
    report = {"files (bytes)": verify_raw_files()}
    df = load_catalogue()
    report["catalogue"] = validate_catalogue(df)
    cov = load_covariance()
    report["covariance"] = validate_covariance(cov)
    flow = select_hubble_flow(df, cov)
    report["selection zHD > 0.01"] = validate_selection(cov, flow)
    return flow, report


if __name__ == "__main__":
    _, full_report = load_hubble_flow()
    for section, results in full_report.items():
        print(section)
        for name, value in results.items():
            print(f"  {name:<38} {value}")
    print("ALL DATA CHECKS PASSED")
