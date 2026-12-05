"""Real financial data: daily returns of 49 US industry portfolios
(Section 6.4.11, Table 14).

Value-weighted daily returns of the 49 industry portfolios of the Kenneth
French data library (CRSP), 2001-2023. Asset returns are a non-physical
network: the industries are coupled through common economic factors and
supply chains, the dependency graph is unknown, and returns alternate between
calm and turbulent periods (volatility clustering), i.e., between regimes of
different energy.

Each trial is one calendar year (T = 248-252 trading days), with each row
centered and normalized as in Javaheri et al. (2024); a random set of M
industries is sampled and noise is added at SNR ~6 dB. Validation trials
(hyperparameter selection of BS-GSR and STSRGL, at M = 20, with the grids of
the traffic experiment): 2003, 2011 and 2019; the 20 other years are the
test trials.

Since no reference graph exists, the learned regimes are assessed instead:
the correlation of the posterior probability of the high-energy state with
the cross-sectional mean squared return of all 49 industries (a realized
volatility), and the persistence of the learned transition matrix.

The data are downloaded once to data/ff49/ (gitignored).
Usage: python -m gsr_vb.experiment_finance [--plot-only]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import io
import json
import sys
import time
import urllib.request
import warnings
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_ground_truth_topology import RESULTS_DIR, SEED, nmse_per_timestep
from gsr_vb.experiment_pemsd7 import HMM_GRID, ST_GRID
from gsr_vb.stats import median_ci, paired_test
from gsr_vb.stsrgl import stsrgl

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip"
DATA = Path(__file__).resolve().parent.parent / "data" / "ff49" / "49_Industry_Portfolios_daily_CSV.zip"
YEARS = list(range(2001, 2024))
VAL_YEARS = [2003, 2011, 2019]
TEST_YEARS = [y for y in YEARS if y not in VAL_YEARS]
N = 49
SNR_DB = 6.0
M_GRID = [10, 20, 29]  # 20, 40, 60 % of the industries
TUNE_M = 20
HMM_ITER = 30
CKPT = RESULTS_DIR / "finance_checkpoint.jsonl"
OUT = RESULTS_DIR / "finance_results.json"
_CACHE = {}


def load():
    """(dates (D,), value-weighted daily returns (D, 49) in percent)."""
    if "R" not in _CACHE:
        if not DATA.exists():
            DATA.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL, DATA)
        z = zipfile.ZipFile(DATA)
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
        start = next(i for i, l in enumerate(lines) if "Average Value Weighted Returns -- Daily" in l) + 2
        rows = []
        for l in lines[start:]:
            if not l.strip() or not l.strip()[0].isdigit():
                break
            rows.append([float(v) for v in l.split(",")])
        A = np.array(rows)
        _CACHE["dates"], _CACHE["R"] = A[:, 0].astype(int), A[:, 1:]
    return _CACHE["dates"], _CACHE["R"]


def year_data(year, M):
    dates, R = load()
    sel = (dates // 10000) == year
    raw = R[sel].T  # (N, T)
    assert raw.shape[0] == N and not np.any(raw <= -99.99), year
    X = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, keepdims=True)
    T = X.shape[1]
    rng = np.random.RandomState([SEED, 97, year, M])
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    return raw, X, sai, clean + sigma * rng.randn(M, T)


def _key(task):
    return "|".join(json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v) for v in task)


def _run(task):
    warnings.filterwarnings("ignore")
    kind, method, params, year, M = task
    raw, X, sai, Y = year_data(year, M)
    T = X.shape[1]
    info = None
    if method == "hmm":
        _, X_hat, info = bsgsr_hmm(Y, sai, HMM_ITER, **params)
    else:
        X_hat, _, _ = stsrgl(Y, sai, sigma_n=params["sigma_n"], alpha0=params["alpha0_rel"] * T, alpha1=params["alpha1"])
    out = {"nmse": nmse_per_timestep(X_hat, X)}
    if kind == "run":
        out["zero_fill"] = nmse_per_timestep(sai.T @ Y, X)
        if info is not None:
            vol = np.mean(raw ** 2, axis=0)  # cross-sectional mean squared return (realized volatility)
            g = info["gamma"][:, 1]  # posterior probability of the high-energy state
            out["A_mean"] = info["A_mean"].tolist()
            out["corr_gamma_vol"] = float(np.corrcoef(g, np.log(vol))[0, 1])
            out["frac_high"] = float(np.mean(g > 0.5))
    return _key(task), out


def _load_ckpt():
    done = {}
    if CKPT.exists():
        with open(CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec["value"]
    return done


def _execute(tasks, done):
    todo = [t for t in tasks if _key(t) not in done]
    if not todo:
        return
    with Pool() as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}] {key}: nmse={val['nmse']:.4f}", flush=True)


def tuned(done, method, grid):
    meds = [float(np.median([done[_key(("tune", method, p, y, TUNE_M))]["nmse"] for y in VAL_YEARS])) for p in grid]
    return grid[int(np.argmin(meds))], meds


def tune_tasks():
    return ([("tune", "hmm", p, y, TUNE_M) for p in HMM_GRID for y in VAL_YEARS]
            + [("tune", "stsrgl", p, y, TUNE_M) for p in ST_GRID for y in VAL_YEARS])


def test_tasks(done):
    hp, _ = tuned(done, "hmm", HMM_GRID)
    sp, _ = tuned(done, "stsrgl", ST_GRID)
    return ([("run", "hmm", hp, y, M) for M in M_GRID for y in TEST_YEARS]
            + [("run", "stsrgl", sp, y, M) for M in M_GRID for y in TEST_YEARS])


def summarize(done):
    hp, hm = tuned(done, "hmm", HMM_GRID)
    sp, sm = tuned(done, "stsrgl", ST_GRID)
    params = {"hmm": hp, "stsrgl": sp}

    def per(method, M, field):
        return [done[_key(("run", method, params[method], y, M))][field] for y in TEST_YEARS]

    s = {"M_grid": M_GRID, "N": N, "hmm_params": hp, "stsrgl_params": sp, "hmm_grid_val": hm,
         "stsrgl_grid_val_min": float(min(sm)), "test_years": TEST_YEARS, "val_years": VAL_YEARS}
    for m in ("hmm", "stsrgl"):
        s[m] = {"nmse": [float(np.median(per(m, M, "nmse"))) for M in M_GRID],
                "nmse_ci": [list(median_ci(per(m, M, "nmse"))) for M in M_GRID]}
    s["zero_fill"] = {"nmse": [float(np.median(per("hmm", M, "zero_fill"))) for M in M_GRID]}
    s["tests"] = {"nmse_vs_stsrgl": [paired_test(per("hmm", M, "nmse"), per("stsrgl", M, "nmse")) for M in M_GRID],
                  "nmse_vs_zero_fill": [paired_test(per("hmm", M, "nmse"), per("hmm", M, "zero_fill"))
                                        for M in M_GRID]}
    A = np.array(per("hmm", TUNE_M, "A_mean"))
    c = per("hmm", TUNE_M, "corr_gamma_vol")
    fh = per("hmm", TUNE_M, "frac_high")
    s["regimes_M20"] = {"A_mean": A.mean(axis=0).tolist(), "A_std": A.std(axis=0).tolist(),
                        "corr_gamma_logvol": {"median": float(np.median(c)), "min": float(np.min(c))},
                        "frac_high_by_year": dict(zip(map(str, TEST_YEARS), fh))}
    return s


def main():
    done = _load_ckpt()
    load()
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        _execute(tune_tasks(), done)
        _execute(test_tasks(done), done)
        print(f"Done in {time.time() - t0:.1f}s")
    s = summarize(done)
    with open(OUT, "w") as f:
        json.dump({"config": {"seed": SEED, "N": N, "years": YEARS, "snr_db": SNR_DB, "hmm_grid": HMM_GRID,
                              "stsrgl_grid": ST_GRID, "source": URL}, "summary": s}, f, indent=2)
    print(json.dumps({k: v for k, v in s.items() if k != "hmm_grid_val"}, indent=1))


if __name__ == "__main__":
    main()
