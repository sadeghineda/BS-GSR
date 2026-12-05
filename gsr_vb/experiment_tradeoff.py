"""Computation-accuracy trade-off for large, highly connected, and rapidly
changing networks (Section 6.4.14, Table 19).

All data are regime-switching signals as in Section 6.4.4 (two regimes,
amplitudes 1 and 3, band-limited on the graph, SNR ~6 dB), with the same
vertices sampled at all time instants.

  scale  : large networks. Random geometric graphs (Gaussian-kernel weights,
           mean degree ~6) with N in {81, 162, 324}, M = 0.6 N, T = 50,
           Omega = round(15 N / 81). One knob of BS-GSR is changed at a time
           from the default (all candidate pairs, G = 400, I = 30):
             cand  : candidate edges restricted to the union of the d nearest
                     neighbors of each vertex in the plane, d in {10, 20}
                     (vertex positions are often known in sensor networks
                     although the dependency graph is not)
             G     : quadrature points G in {25, 50, 100}
             I     : VB iterations I in {5, 10, 20}
           plus STSRGL as a reference. 10 trials per setting (5 at N = 324); wall-clock time
           of one run (single thread), signal NMSE, edge AUC.
  density: highly connected networks. Random geometric graphs with N = 81 and
           mean degree in {6, 12, 24, 48}, M = 50, T = 100: BS-GSR (all pairs and
           d = 10 nearest neighbors) and STSRGL; 20 trials.
  switch : rapidly changing regimes. Kronecker graphs (N = 81), M = 50,
           T = 100, symmetric transition matrix with stay probability
           p in {0.95, 0.8, 0.5, 0.2} (expected regime duration 20, 5, 2,
           1.25 time instants): BS-GSR with learned A, the stationary mixture,
           a single state, and STSRGL; 20 trials; signal NMSE and fraction of
           correctly recovered regimes.

Hyperparameters. The best Weibull scale shrinks as the number of candidate
pairs grows (about 0.03 at N=81, 0.01 at N=162, 0.003 at N=324 with all pairs),
so for "scale" and "density" lambda_w (k_w = 0.5) is selected for every level
and for every candidate set on 3 validation trials (indices 1000+) by the
median signal NMSE; the G and I variants use the lambda_w of the default.
STSRGL is tuned at every level on the same trials over sigma_n = 1,
alpha0/T in {0.01, 0.1, 1}, alpha1 in {20, 100}. For "switch" (the setting of
Section 6.4.7), the parameters selected there are used: (k_w, lambda_w) =
(0.5, 0.1) and (sigma_n, alpha0/T, alpha1) = (1, 0.1, 100).

Usage: python -m gsr_vb.experiment_tradeoff [scale|density|switch ...] [--plot-only]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.spatial.distance import cdist

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_ground_truth_topology import RESULTS_DIR, SEED, make_graph, nmse_per_timestep
from gsr_vb.experiment_hmm_temporal import AMPLITUDES
from gsr_vb.experiment_stsrgl import edge_auc
from gsr_vb.stats import median_ci, paired_test
from gsr_vb.stsrgl import stsrgl

SNR_DB = 6.0
HMM = {"k_w": 0.5, "lam_w": 0.1}
ST = {"sigma_n": 1.0, "alpha0_rel": 0.1, "alpha1": 100.0}
A_DEFAULT = np.array([[0.9, 0.1], [0.2, 0.8]])

SCALE_N = [81, 162, 324]
SCALE_T = 50
SCALE_TRIALS = 10
SCALE_VARIANTS = ([("default", {})] + [("cand", {"d": d}) for d in (10, 20)]
                  + [("G", {"G": g}) for g in (25, 50, 100)] + [("I", {"I": i}) for i in (5, 10, 20)]
                  + [("stsrgl", {})])
DENSITY_DEG = [6, 12, 24, 48]  # degree 4 is rarely connected at N = 81
DENSITY_VARIANTS = [("default", {}), ("cand", {"d": 10}), ("stsrgl", {})]
SWITCH_P = [0.95, 0.8, 0.5, 0.2]
SWITCH_VARIANTS = [("hmm", {}), ("stationary", {"stationary": True}), ("single", {"R": 1}), ("stsrgl", {})]
N_TRIALS = 20
N_VAL = 3
VAL_OFFSET = 1000
LAM_GRID = [0.001, 0.003, 0.01, 0.03, 0.1]
LAM_GRID_LARGE = [0.001, 0.003, 0.01]  # N = 324 (a pilot run showed that larger scales are far worse there)


def lam_grid(part, level):
    return LAM_GRID_LARGE if (part, level) == ("scale", 324) else LAM_GRID


def n_test(part, level):
    if part == "scale":
        return 5 if level == 324 else SCALE_TRIALS
    return N_TRIALS
ST_GRID = [{"sigma_n": 1.0, "alpha0_rel": a0, "alpha1": a1} for a0 in (0.01, 0.1, 1.0) for a1 in (20.0, 100.0)]
CKPT = RESULTS_DIR / "tradeoff_checkpoint.jsonl"
OUT = RESULTS_DIR / "tradeoff_results.json"


def rgg(N, mean_degree, rng):
    """Connected random geometric graph in the unit square with Gaussian-kernel weights."""
    r = np.sqrt(mean_degree / (np.pi * (N - 1)))
    for _ in range(1000):
        pos = rng.rand(N, 2)
        D = cdist(pos, pos)
        A = (D < r) & ~np.eye(N, dtype=bool)
        L = np.diag(A.sum(axis=1)) - A
        if np.sum(np.linalg.eigvalsh(L.astype(float)) < 1e-9) == 1:  # connected
            W = A * np.exp(-D ** 2 / (2 * (r / 2) ** 2))
            return W, pos
    raise RuntimeError("no connected graph")


def regime_signals(W, T, omega, A, rng):
    L = np.diag(W.sum(axis=1)) - W
    U = np.linalg.eigh(L)[1][:, :omega]
    p01, p10 = A[0, 1], A[1, 0]
    s = np.empty(T, int)
    s[0] = rng.rand() < p01 / (p01 + p10)
    for t in range(1, T):
        s[t] = rng.rand() < A[s[t - 1], 1]
    return (U @ rng.randn(omega, T)) * AMPLITUDES[s][None, :], s


def observe(X, M, rng):
    N, T = X.shape
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    return sai, clean + sigma * rng.randn(M, T)


def make_data(part, level, trial):
    """Returns (W_true, positions or None, X, s, sai, Y)."""
    if part == "scale":
        N = level
        rng = np.random.RandomState([SEED, 98, N, trial])
        W, pos = rgg(N, 6.0, rng)
        X, s = regime_signals(W, SCALE_T, int(round(15 * N / 81)), A_DEFAULT, rng)
        sai, Y = observe(X, int(round(0.6 * N)), rng)
        return W, pos, X, s, sai, Y
    if part == "density":
        rng = np.random.RandomState([SEED, 99, level, trial])
        W, pos = rgg(81, float(level), rng)
        X, s = regime_signals(W, 100, 15, A_DEFAULT, rng)
        sai, Y = observe(X, 50, rng)
        return W, pos, X, s, sai, Y
    rng = np.random.RandomState([SEED, 100, int(level * 100), trial])  # switch
    W, _ = make_graph(rng)
    A = np.array([[level, 1 - level], [1 - level, level]])
    X, s = regime_signals(W, 100, 15, A, rng)
    sai, Y = observe(X, 50, rng)
    return W, None, X, s, sai, Y


def knn_candidates(pos, d):
    D = cdist(pos, pos)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :d]
    C = np.zeros(D.shape, bool)
    C[np.repeat(np.arange(len(pos)), d), nn.ravel()] = True
    return C | C.T


def _key(task):
    return "|".join(json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v) for v in task)


def _run(task):
    warnings.filterwarnings("ignore")
    part, level, variant, opts, trial, params = task
    W, pos, X, s, sai, Y = make_data(part, level, trial)
    N, T = X.shape
    out = {}
    t0 = time.perf_counter()
    if variant == "stsrgl":
        X_hat, _, L_hat = stsrgl(Y, sai, sigma_n=params["sigma_n"], alpha0=params["alpha0_rel"] * T,
                                 alpha1=params["alpha1"])
        W_hat = -L_hat * (1 - np.eye(N))
        out["time"] = time.perf_counter() - t0
    else:
        kw = {"k_w": HMM["k_w"], "lam_w": params["lam_w"]}
        kw["num_iter"] = opts.get("I", 30)
        kw["grid_size"] = opts.get("G", 400)
        if "d" in opts:
            kw["candidate"] = knn_candidates(pos, opts["d"])
            out["candidate_recall"] = float(np.mean(kw["candidate"][W > 0]))
        for k in ("stationary", "R"):
            if k in opts:
                kw[k] = opts[k]
        W_hat, X_hat, info = bsgsr_hmm(Y, sai, **kw)
        out["time"] = time.perf_counter() - t0
        if kw.get("R", 2) > 1:
            out["acc"] = float(np.mean(np.argmax(info["gamma"], axis=1) == s))
    out["nmse"] = nmse_per_timestep(X_hat, X)
    out["auc"] = edge_auc(W, W_hat)
    return _key(task), out


def _tune_name(v, o):
    """Variants that share their hyperparameters: G and I use those of the default."""
    if v in ("G", "I"):
        return ("default", {})
    return (v, o)


def tune_tasks(parts):
    t = []
    for part, levels, variants in (("scale", SCALE_N, SCALE_VARIANTS), ("density", DENSITY_DEG, DENSITY_VARIANTS)):
        if part not in parts:
            continue
        for l in levels:
            for v, o in variants:
                if v in ("G", "I"):
                    continue
                grid = ST_GRID if v == "stsrgl" else [{"lam_w": lw} for lw in lam_grid(part, l)]
                t += [(part, l, v, o, VAL_OFFSET + i, p) for p in grid for i in range(N_VAL)]
    return t


def best_params(done, part, level, v, o):
    if part == "switch":
        return dict(ST) if v == "stsrgl" else {"lam_w": HMM["lam_w"]}
    v, o = _tune_name(v, o)
    grid = ST_GRID if v == "stsrgl" else [{"lam_w": lw} for lw in lam_grid(part, level)]
    meds = [np.median([done[_key((part, level, v, o, VAL_OFFSET + i, p))]["nmse"] for i in range(N_VAL)])
            for p in grid]
    return grid[int(np.argmin(meds))]


def test_tasks(parts, done):
    t = []
    for part, levels, variants, n in (("scale", SCALE_N, SCALE_VARIANTS, SCALE_TRIALS),
                                      ("density", DENSITY_DEG, DENSITY_VARIANTS, N_TRIALS),
                                      ("switch", SWITCH_P, SWITCH_VARIANTS, N_TRIALS)):
        if part in parts:
            t += [(part, l, v, o, i, best_params(done, part, l, v, o)) for l in levels for v, o in variants
                  for i in range(n_test(part, l))]
    return t


def _load():
    done = {}
    if CKPT.exists():
        with open(CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec["value"]
    return done


def _execute(todo_all, done, workers):
    todo = [t for t in todo_all if _key(t) not in done]
    if not todo:
        return
    # longest tasks first, so that the pool stays busy
    todo.sort(key=lambda t: -(t[1] if t[0] == "scale" else 0))
    with Pool(workers) as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}] {key}: nmse={val['nmse']:.4f} time={val['time']:.1f}s", flush=True)


def summarize(done):
    res = {}
    for part, levels, variants, n in (("scale", SCALE_N, SCALE_VARIANTS, SCALE_TRIALS),
                                      ("density", DENSITY_DEG, DENSITY_VARIANTS, N_TRIALS),
                                      ("switch", SWITCH_P, SWITCH_VARIANTS, N_TRIALS)):
        try:
            keys = {(l, v, json.dumps(o)): best_params(done, part, l, v, o) for l in levels for v, o in variants}
        except KeyError:
            continue
        if not all(_key((part, l, v, o, i, keys[l, v, json.dumps(o)])) in done
                   for l in levels for v, o in variants for i in range(n_test(part, l))):
            continue
        r = {"levels": levels}
        ref = variants[0]
        for l in levels:
            e = {}
            for v, o in variants:
                rows = [done[_key((part, l, v, o, i, keys[l, v, json.dumps(o)]))] for i in range(n_test(part, l))]
                name = v if not o else f"{v}={list(o.values())[0]}"
                e[name] = {f: float(np.median([x[f] for x in rows])) for f in rows[0]}
                e[name]["nmse_ci"] = list(median_ci([x["nmse"] for x in rows]))
                e[name]["params"] = keys[l, v, json.dumps(o)]
                if (v, o) != ref:
                    base = [done[_key((part, l, ref[0], ref[1], i, keys[l, ref[0], json.dumps(ref[1])]))]
                            for i in range(n_test(part, l))]
                    e[name]["test_vs_" + ref[0]] = paired_test([x["nmse"] for x in base], [x["nmse"] for x in rows])
            r[str(l)] = e
        res[part] = r
    return res


def main():
    parts = [a for a in sys.argv[1:] if a in ("scale", "density", "switch")] or ["scale", "density", "switch"]
    done = _load()
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        _execute(tune_tasks(parts), done, workers=6)  # N = 324 with all pairs needs ~0.5 GB per run
        _execute(test_tasks(parts, done), done, workers=6)
        print(f"Done in {time.time() - t0:.1f}s")
    s = summarize(done)
    with open(OUT, "w") as f:
        json.dump({"config": {"seed": SEED, "snr_db": SNR_DB, "hmm": HMM, "stsrgl": ST, "scale_T": SCALE_T},
                   "summary": s}, f, indent=2)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
