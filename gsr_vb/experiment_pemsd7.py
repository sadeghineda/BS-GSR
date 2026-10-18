"""Real traffic data: PeMSD7(M) (Section 6.4.7, Fig. 11).

Speeds of N=228 loop detectors of the California freeway network (Caltrans
PeMS, district 7), 5-minute averages on 44 weekdays of May-June 2012, as
released with STGCN (Yu, Yin & Zhu, IJCAI 2018). Traffic speed has strongly
non-stationary dynamics with recurrent regimes (free flow at night and midday,
congestion in the rush hours) and an unknown dependency graph.

Each trial is one weekday (T = 288 time instants), with each row centered and
normalized as in Javaheri et al. (2024); a new random set of M sensors is
sampled and noise is added at SNR ~6 dB. Test trials: days 0..19; validation
trials (hyperparameter selection of BS-GSR and STSRGL): days 20..22.

Methods: BS-GSR (gsr_vb/bsgsr_hmm.py), STSRGL (gsr_vb/stsrgl.py), and zero
filling. JISG is optional (--with-jisg, only at M = 46 with the hyperparameters
selected for the synthetic data): it takes about 13 min per run at this size
single-threaded and about 20 min with 6 parallel workers, so it was not included
in the reported results. Learned graphs are compared,
by the AUC of their weights, with the road-distance graph of the dataset
(thresholded Gaussian kernel as in STGCN), which is a proxy for the true
dependency graph.

The data are downloaded once to data/pemsd7/ (gitignored).
Usage: python -m gsr_vb.experiment_pemsd7 [--with-jisg] [--plot-only]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import io
import itertools
import json
import sys
import time
import urllib.request
import warnings
import zipfile
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_ground_truth_topology import FIGURE_DIR, RESULTS_DIR, SEED, nmse_per_timestep
from gsr_vb.harary import k_regular_harary
from gsr_vb.jisg import fit as jisg_fit
from gsr_vb.stats import errorbar_args, median_ci, paired_test
from gsr_vb.stsrgl import stsrgl

URL = "https://github.com/VeritasYin/STGCN_IJCAI-18/raw/master/dataset/PeMSD7_Full.zip"
DATA = Path(__file__).resolve().parent.parent / "data" / "pemsd7" / "PeMSD7_Full.zip"
N, T = 228, 288
SNR_DB = 6.0
M_GRID = [23, 46, 91, 137]  # 10, 20, 40, 60 % of the sensors
TEST_DAYS = list(range(20))
VAL_DAYS = [20, 21, 22]
TUNE_M = 46
JISG_M = 46
JISG_PARAMS = (100.0, 0.1, 0.01)  # selected for the synthetic data (Fig. 3); tuning is infeasible at this size
HMM_ITER = 30
HMM_GRID = [{"k_w": k, "lam_w": l} for k in (0.5, 1.0) for l in (0.003, 0.01, 0.03, 0.1, 0.3)]
ST_GRID = [{"sigma_n": s, "alpha0_rel": a0, "alpha1": a1}
           for s, a0, a1 in itertools.product([0.1, 0.3, 1.0, 3.0, 10.0], [0.01, 0.1, 1.0, 10.0], [1.0, 5.0, 20.0, 100.0])]
N_WORKERS = 6  # one BS-GSR run needs ~0.7 GB
CKPT = RESULTS_DIR / "pemsd7_checkpoint.jsonl"
OUT = RESULTS_DIR / "pemsd7_results.json"
_CACHE = {}


def load():
    """(speeds (44*288, 228), road distances (228, 228))."""
    if "V" not in _CACHE:
        if not DATA.exists():
            DATA.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL, DATA)
        z = zipfile.ZipFile(DATA)
        _CACHE["V"] = np.loadtxt(io.TextIOWrapper(z.open("PeMSD7_V_228.csv")), delimiter=",")
        _CACHE["D"] = np.loadtxt(io.TextIOWrapper(z.open("PeMSD7_W_228.csv")), delimiter=",")
    return _CACHE["V"], _CACHE["D"]


def reference_graph():
    """Road-distance graph as in STGCN: w = exp(-(d/1e4)^2 / 0.1), kept if w >= 0.5."""
    _, D = load()
    W = np.exp(-(D / 1e4) ** 2 / 0.1)
    W = W * (W >= 0.5)
    np.fill_diagonal(W, 0.0)
    return np.maximum(W, W.T)


def day_data(day, M, seed_tag):
    V, _ = load()
    raw = V[day * T:(day + 1) * T].T  # (N, T) speeds in mph
    X = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, keepdims=True)
    rng = np.random.RandomState([SEED, 93, day, M, seed_tag])
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    return raw, X, sai, clean + sigma * rng.randn(M, T)


def edge_auc(W_ref, W_hat):
    iu = np.triu_indices(N, 1)
    score, label = np.abs(W_hat[iu]), W_ref[iu] > 0
    n1, n0 = label.sum(), (~label).sum()
    return float((rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _key(task):
    return "|".join(json.dumps(v, sort_keys=True) if isinstance(v, (dict, list, tuple)) else str(v) for v in task)


def _run(task):
    warnings.filterwarnings("ignore")
    kind, method, params, day, M = task
    raw, X, sai, Y = day_data(day, M, 0)
    t0 = time.time()
    info = None
    if method == "hmm":
        W, X_hat, info = bsgsr_hmm(Y, sai, HMM_ITER, **params)
    elif method == "stsrgl":
        X_hat, _, L = stsrgl(Y, sai, sigma_n=params["sigma_n"], alpha0=params["alpha0_rel"] * T, alpha1=params["alpha1"])
        W = -L * (1 - np.eye(N))
    else:  # jisg
        A, X_hat = jisg_fit(Y, sai, k_regular_harary(N, 30).astype(bool), *params, max_iter=50)
        W = np.abs(A) + np.abs(A).T
    out = {"nmse": nmse_per_timestep(X_hat, X), "time": time.time() - t0}
    if kind == "run":
        out["auc"] = edge_auc(reference_graph(), W)
        out["zero_fill"] = nmse_per_timestep(sai.T @ Y, X)
        if info is not None:
            out["A_mean"] = info["A_mean"].tolist()
            out["gamma_high"] = info["gamma"][:, 1].tolist()  # posterior probability of the high-energy state
    return _key(task), out


def _load():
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
    with Pool(N_WORKERS) as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            short = {k: v for k, v in val.items() if k not in ("gamma_high", "A_mean")}
            print(f"  [{len(done)}] {key}: {short}", flush=True)


def tuned(done, method, grid):
    meds = [float(np.median([done[_key(("tune", method, p, d, TUNE_M))]["nmse"] for d in VAL_DAYS])) for p in grid]
    return grid[int(np.argmin(meds))], meds


def tune_tasks():
    return ([("tune", "hmm", p, d, TUNE_M) for p in HMM_GRID for d in VAL_DAYS]
            + [("tune", "stsrgl", p, d, TUNE_M) for p in ST_GRID for d in VAL_DAYS])


def test_tasks(done):
    hp, _ = tuned(done, "hmm", HMM_GRID)
    sp, _ = tuned(done, "stsrgl", ST_GRID)
    tasks = ([("run", "hmm", hp, d, M) for M in M_GRID for d in TEST_DAYS]
             + [("run", "stsrgl", sp, d, M) for M in M_GRID for d in TEST_DAYS])
    if "--with-jisg" in sys.argv:
        tasks += [("run", "jisg", JISG_PARAMS, d, JISG_M) for d in TEST_DAYS]
    return tasks


def summarize(done):
    hp, hm = tuned(done, "hmm", HMM_GRID)
    sp, sm = tuned(done, "stsrgl", ST_GRID)
    params = {"hmm": hp, "stsrgl": sp, "jisg": JISG_PARAMS}

    def per(method, M, field):
        return [done[_key(("run", method, params[method], d, M))][field] for d in TEST_DAYS]

    s = {"M_grid": M_GRID, "hmm_params": hp, "stsrgl_params": sp, "jisg_params": JISG_PARAMS,
         "hmm_grid_val": hm, "stsrgl_grid_val_min": float(min(sm))}
    for m in ("hmm", "stsrgl"):
        s[m] = {f: [float(np.median(per(m, M, f))) for M in M_GRID] for f in ("nmse", "auc", "time")}
        s[m].update({f + "_ci": [list(median_ci(per(m, M, f))) for M in M_GRID] for f in ("nmse", "auc")})
    s["zero_fill"] = {"nmse": [float(np.median(per("hmm", M, "zero_fill"))) for M in M_GRID],
                      "nmse_ci": [list(median_ci(per("hmm", M, "zero_fill"))) for M in M_GRID]}
    jisg_done = all(_key(("run", "jisg", JISG_PARAMS, d, JISG_M)) in done for d in TEST_DAYS)
    if jisg_done:
        j = per("jisg", JISG_M, "nmse")
        s["jisg"] = {"M": JISG_M, "nmse": float(np.median(j)), "nmse_ci": list(median_ci(j)),
                     "auc": float(np.median(per("jisg", JISG_M, "auc"))),
                     "time": float(np.median(per("jisg", JISG_M, "time")))}
    s["tests"] = {
        "nmse_vs_stsrgl": [paired_test(per("hmm", M, "nmse"), per("stsrgl", M, "nmse")) for M in M_GRID],
        "nmse_vs_zero_fill": [paired_test(per("hmm", M, "nmse"), per("hmm", M, "zero_fill")) for M in M_GRID],
        "auc_vs_stsrgl": [paired_test(per("hmm", M, "auc"), per("stsrgl", M, "auc"), lower_is_better=False)
                          for M in M_GRID],
    }
    if jisg_done:
        s["tests"]["nmse_vs_jisg"] = paired_test(per("hmm", JISG_M, "nmse"), j)
    A = np.array(per("hmm", 91, "A_mean"))
    s["A_mean_M91"] = A.mean(axis=0).tolist()
    s["A_std_M91"] = A.std(axis=0).tolist()
    return s


def plot(s, done):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    for m, label, c, mk, ls, dx in (("hmm", "BS-GSR", "black", "v", "-", -2),
                                    ("stsrgl", "STSRGL", "tab:red", "s", "--", 0),
                                    ("zero_fill", "Zero filling", "gray", None, ":", 2)):
        med, yerr = errorbar_args([{"median": a, "ci_low": b[0], "ci_high": b[1]}
                                   for a, b in zip(s[m]["nmse"], s[m]["nmse_ci"])])
        ax.errorbar(np.array(s["M_grid"]) + dx, med, yerr=yerr, color=c, marker=mk, linestyle=ls, label=label,
                    capsize=2, elinewidth=0.8)
    if "jisg" in s:
        j = s["jisg"]
        ax.errorbar([j["M"] + 4], [j["nmse"]], yerr=[[j["nmse"] - j["nmse_ci"][0]], [j["nmse_ci"][1] - j["nmse"]]],
                    color="tab:blue", marker="o", linestyle="none", label="JISG", capsize=2)
    ax.set_xlabel("Number of sampled sensors $M$ (of $N=228$)")
    ax.set_ylabel("NMSE")
    ax.set_title("PeMSD7 traffic speeds, $T=288$ (one weekday)")
    ax.grid(True)
    ax.legend(fontsize=8)

    # regimes found on one test day: mean speed of all sensors and P(high-energy state)
    ax = axes[1]
    day = TEST_DAYS[0]
    raw, *_ = day_data(day, 91, 0)
    hours = np.arange(T) * 5 / 60
    ax.plot(hours, raw.mean(axis=0), color="tab:blue", label="Mean speed of all sensors")
    ax.set_xlabel("Time of day (h)")
    ax.set_ylabel("Speed (mph)", color="tab:blue")
    ax2 = ax.twinx()
    g = done[_key(("run", "hmm", s["hmm_params"], day, 91))]["gamma_high"]
    ax2.fill_between(hours, 0, g, color="tab:orange", alpha=0.35, step="mid", label="P(high-energy state)")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Posterior state probability", color="tab:orange")
    ax.set_title(f"Regimes learned by BS-GSR (day {day + 1}, $M=91$)")
    ax.grid(True)
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "pemsd7.png", dpi=200)
    plt.close(fig)


def main():
    done = _load()
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        load()
        _execute(tune_tasks(), done)
        _execute(test_tasks(done), done)
        print(f"Done in {time.time() - t0:.1f}s")
    s = summarize(done)
    with open(OUT, "w") as f:
        json.dump({"config": {"seed": SEED, "N": N, "T": T, "snr_db": SNR_DB, "test_days": TEST_DAYS,
                              "val_days": VAL_DAYS, "hmm_grid": HMM_GRID, "stsrgl_grid": ST_GRID,
                              "jisg_M": JISG_M, "source": URL},
                   "summary": s}, f, indent=2)
    plot(s, done)
    print(json.dumps({k: v for k, v in s.items() if k not in ("hmm_grid_val",)}, indent=1))


if __name__ == "__main__":
    main()
