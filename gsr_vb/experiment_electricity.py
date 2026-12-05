"""Real electricity-load data (Section 6.4.10, Table 13).

Hourly actual load of N = 28 European countries (ENTSO-E transparency
platform, as released by Open Power System Data, time series package
2020-10-06), 2018-2019. Countries with more than 100 missing hours in this
period (UA, LU, CY) are excluded; GB is not available at the country level.
Electricity load has recurrent regimes (day/night, weekdays/weekends) and
couples the countries through weather, economic activity, and the
interconnected grid, whose topology is not the dependency graph of the loads.

Each trial is one week (T = 168, Monday 00:00 UTC) without missing values,
with each row centered and normalized as in Javaheri et al. (2024); a random
set of M countries is sampled and noise is added at SNR ~6 dB. Test trials: 20
weeks spread evenly over the two years; validation trials (hyperparameter
selection of BS-GSR and STSRGL): 3 other weeks.

Methods: BS-GSR (gsr_vb/bsgsr_hmm.py), STSRGL (gsr_vb/stsrgl.py), zero filling.
Learned graphs are compared, by the AUC of their weights, with the graph of
countries that share a land border or a submarine interconnector in operation
by 2018 (a proxy for the dependency graph).

The data are downloaded once to data/opsd/ (gitignored).
Usage: python -m gsr_vb.experiment_electricity [--plot-only]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import itertools
import json
import sys
import time
import urllib.request
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_ground_truth_topology import RESULTS_DIR, SEED, nmse_per_timestep
from gsr_vb.experiment_pemsd7 import HMM_GRID, ST_GRID
from gsr_vb.experiment_stsrgl import edge_auc
from gsr_vb.stats import median_ci, paired_test
from gsr_vb.stsrgl import stsrgl

URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "opsd"
CSV = DATA_DIR / "time_series_60min_singleindex.csv"
CACHE = DATA_DIR / "load_2018_2019.npz"
COUNTRIES = ["AT", "BE", "BG", "CH", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GR", "HR", "HU", "IE", "IT",
             "LT", "LV", "ME", "NL", "NO", "PL", "PT", "RO", "RS", "SE", "SI", "SK"]
# land borders between the countries above
LAND = ["AT-CH", "AT-CZ", "AT-DE", "AT-HU", "AT-IT", "AT-SI", "AT-SK", "BE-FR", "BE-NL", "BE-DE", "BG-GR", "BG-RO",
        "BG-RS", "CH-DE", "CH-FR", "CH-IT", "CZ-DE", "CZ-PL", "CZ-SK", "DE-DK", "DE-FR", "DE-NL", "DE-PL", "EE-LV",
        "ES-FR", "ES-PT", "FI-NO", "FI-SE", "FR-IT", "HR-HU", "HR-SI", "HR-RS", "HR-ME", "HU-RO", "HU-RS", "HU-SK",
        "HU-SI", "IT-SI", "LT-LV", "LT-PL", "NO-SE", "PL-SK", "RO-RS", "RS-ME"]
# submarine interconnectors in operation by 2018 (Skagerrak, Konti-Skan/Oresund, Baltic Cable, SwePol, NorNed,
# Estlink, NordBalt, GRITA)
SEA = ["DK-NO", "DK-SE", "DE-SE", "PL-SE", "NL-NO", "FI-EE", "SE-LT", "IT-GR"]
N, T = len(COUNTRIES), 168
SNR_DB = 6.0
M_GRID = [6, 11, 17]  # 20, 40, 60 % of the countries
TUNE_M = 11
N_TEST, N_VAL = 20, 3
HMM_ITER = 30
CKPT = RESULTS_DIR / "electricity_checkpoint.jsonl"
OUT = RESULTS_DIR / "electricity_results.json"
_CACHE = {}


def load():
    """(load (hours, N) in MW, start hour index of the complete weeks)."""
    if "X" not in _CACHE:
        if not CACHE.exists():
            import pandas as pd
            if not CSV.exists():
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(URL, CSV)
            df = pd.read_csv(CSV, index_col="utc_timestamp", parse_dates=True, low_memory=False)
            sub = df.loc["2018-01-01":"2019-12-31", [f"{c}_load_actual_entsoe_transparency" for c in COUNTRIES]]
            start = int(np.argmax(sub.index.dayofweek == 0))  # first Monday 00:00 UTC
            V = sub.to_numpy(dtype=float)
            weeks = [s for s in range(start, V.shape[0] - T + 1, T) if not np.isnan(V[s:s + T]).any()]
            np.savez(CACHE, V=V, weeks=np.array(weeks), first=str(sub.index[0]))
        z = np.load(CACHE)
        _CACHE["X"], _CACHE["weeks"] = z["V"], z["weeks"]
    return _CACHE["X"], _CACHE["weeks"]


def split():
    """Test weeks spread evenly over the complete weeks; validation weeks in between."""
    _, weeks = load()
    test_idx = np.round(np.linspace(0, len(weeks) - 1, N_TEST)).astype(int)
    rest = np.setdiff1d(np.arange(len(weeks)), test_idx)
    val_idx = rest[np.round(np.linspace(0, len(rest) - 1, N_VAL + 2)).astype(int)[1:-1]]
    return [int(weeks[i]) for i in test_idx], [int(weeks[i]) for i in val_idx]


def reference_graph():
    W = np.zeros((N, N))
    for pair in LAND + SEA:
        a, b = (COUNTRIES.index(c) for c in pair.split("-"))
        W[a, b] = W[b, a] = 1.0
    return W


def week_data(start, M):
    V, _ = load()
    raw = V[start:start + T].T  # (N, T)
    X = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, keepdims=True)
    rng = np.random.RandomState([SEED, 96, start, M])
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
    kind, method, params, start, M = task
    raw, X, sai, Y = week_data(start, M)
    info = None
    if method == "hmm":
        W, X_hat, info = bsgsr_hmm(Y, sai, HMM_ITER, **params)
    else:
        X_hat, _, L = stsrgl(Y, sai, sigma_n=params["sigma_n"], alpha0=params["alpha0_rel"] * T, alpha1=params["alpha1"])
        W = -L * (1 - np.eye(N))
    out = {"nmse": nmse_per_timestep(X_hat, X)}
    if kind == "run":
        out["auc"] = edge_auc(reference_graph(), W)
        out["zero_fill"] = nmse_per_timestep(sai.T @ Y, X)
        if info is not None:
            out["A_mean"] = info["A_mean"].tolist()
            out["gamma_high"] = info["gamma"][:, 1].tolist()
            out["mean_load"] = raw.sum(axis=0).tolist()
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
    _, val = split()
    meds = [float(np.median([done[_key(("tune", method, p, w, TUNE_M))]["nmse"] for w in val])) for p in grid]
    return grid[int(np.argmin(meds))], meds


def tune_tasks():
    _, val = split()
    return ([("tune", "hmm", p, w, TUNE_M) for p in HMM_GRID for w in val]
            + [("tune", "stsrgl", p, w, TUNE_M) for p in ST_GRID for w in val])


def test_tasks(done):
    test, _ = split()
    hp, _ = tuned(done, "hmm", HMM_GRID)
    sp, _ = tuned(done, "stsrgl", ST_GRID)
    return ([("run", "hmm", hp, w, M) for M in M_GRID for w in test]
            + [("run", "stsrgl", sp, w, M) for M in M_GRID for w in test])


def summarize(done):
    test, val = split()
    hp, hm = tuned(done, "hmm", HMM_GRID)
    sp, sm = tuned(done, "stsrgl", ST_GRID)
    params = {"hmm": hp, "stsrgl": sp}

    def per(method, M, field):
        return [done[_key(("run", method, params[method], w, M))][field] for w in test]

    s = {"M_grid": M_GRID, "N": N, "hmm_params": hp, "stsrgl_params": sp, "hmm_grid_val": hm,
         "stsrgl_grid_val_min": float(min(sm)), "test_weeks": test, "val_weeks": val,
         "reference_edges": len(LAND) + len(SEA)}
    for m in ("hmm", "stsrgl"):
        s[m] = {f: [float(np.median(per(m, M, f))) for M in M_GRID] for f in ("nmse", "auc")}
        s[m].update({f + "_ci": [list(median_ci(per(m, M, f))) for M in M_GRID] for f in ("nmse", "auc")})
    s["zero_fill"] = {"nmse": [float(np.median(per("hmm", M, "zero_fill"))) for M in M_GRID]}
    s["tests"] = {
        "nmse_vs_stsrgl": [paired_test(per("hmm", M, "nmse"), per("stsrgl", M, "nmse")) for M in M_GRID],
        "nmse_vs_zero_fill": [paired_test(per("hmm", M, "nmse"), per("hmm", M, "zero_fill")) for M in M_GRID],
        "auc_vs_stsrgl": [paired_test(per("hmm", M, "auc"), per("stsrgl", M, "auc"), lower_is_better=False)
                          for M in M_GRID]}
    A = np.array(per("hmm", 11, "A_mean"))
    s["A_mean_M11"], s["A_std_M11"] = A.mean(axis=0).tolist(), A.std(axis=0).tolist()
    # does the high-energy state follow the daily cycle? correlation of P(high) with the total load
    corr = [float(np.corrcoef(g, l)[0, 1]) for g, l in zip(per("hmm", 11, "gamma_high"), per("hmm", 11, "mean_load"))]
    s["corr_gamma_high_total_load_M11"] = {"median": float(np.median(corr)), "min": float(np.min(corr))}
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
        json.dump({"config": {"seed": SEED, "N": N, "T": T, "snr_db": SNR_DB, "countries": COUNTRIES,
                              "land_borders": LAND, "submarine_links": SEA, "hmm_grid": HMM_GRID,
                              "stsrgl_grid": ST_GRID, "source": URL}, "summary": s}, f, indent=2)
    print(json.dumps({k: v for k, v in s.items() if k != "hmm_grid_val"}, indent=1))


if __name__ == "__main__":
    main()
