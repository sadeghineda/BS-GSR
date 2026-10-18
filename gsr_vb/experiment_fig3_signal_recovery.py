"""Fig. 3 of the paper: NMSE of graph signal recovery on the
synthetic setup, merged with the ground-truth-topology baseline.

Data per trial (N=81, K=20, SNR ~6 dB, M random nodes) is generated exactly as
in experiment_ground_truth_topology.py, so for Omega=15 the stored BS-GSR
results (unknown and ground-truth topology) are reused; a checksum on the
zero-fill NMSE verifies the data is identical. Added here:

  * JISG (unknown topology; same Harary candidate neighborhood as BS-GSR),
    hyperparameters tuned once per Omega by cross-validation.
  * ESSS (known topology): given the true Laplacian and the true bandwidth,
    and -- as in Anis et al. (2016) -- sampling the M nodes chosen by its own
    greedy sampling-set selection rather than the random nodes.

Both are run for Omega=15 and Omega=25, as in Fig. 3. ESSS is
kept in the results JSON but not plotted (the paper's Fig. 3 shows only the
unknown-topology methods and the ground-truth-topology baseline). Each
(method, Omega, M, trial) result is checkpointed, so an interrupted run
resumes where it stopped.

Usage: python -m gsr_vb.experiment_fig3_signal_recovery [--plot-only]
"""
import os

# one BLAS thread per worker process; the workers already use all cores
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import time
import warnings
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gsr_vb.esss import reconstruct as esss_reconstruct, select_sampling_set
from gsr_vb.experiment_ground_truth_topology import (
    FIGURE_DIR, K, M_GRID, N, N_NEI, N_TRIALS, RESULTS_DIR, SEED, SNR_DB, make_graph, nmse_per_timestep,
)
from gsr_vb.harary import k_regular_harary
from gsr_vb.jisg import fit as jisg_fit, select_hyperparameters
from gsr_vb.stats import errorbar_args, median_with_ci

OMEGAS = [15, 25]
TUNE_M = 50
CKPT = RESULTS_DIR / "fig3_checkpoint.jsonl"
BSGSR_RESULTS = RESULTS_DIR / "ground_truth_topology_results.json"


def make_data(omega, M, trial):
    """Same RNG call sequence as experiment_ground_truth_topology.run_trial;
    Omega=15 reproduces its data exactly, Omega=25 uses its own seed."""
    seed = [SEED, M, trial] if omega == 15 else [SEED, M, trial, omega]
    rng = np.random.RandomState(seed)
    W, L = make_graph(rng)
    _, U = np.linalg.eigh(L)
    X = U[:, :omega] @ rng.randn(omega, K)
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    Y = clean + sigma * rng.randn(M, K)
    return L, X, sai, Y, clean, sigma


def _key(task):
    return "|".join(str(t) for t in task)


def _run_task(task):
    warnings.filterwarnings("ignore")
    kind, omega, M, trial = task
    L, X, sai, Y, clean, sigma = make_data(omega, M, trial)
    adj = k_regular_harary(N, N_NEI).astype(bool)
    if kind == "tune":
        return _key(task), list(select_hyperparameters(Y, sai, adj, clean, seed=SEED))
    if kind == "check":  # data checksum against the stored BS-GSR run
        return _key(task), nmse_per_timestep(sai.T @ Y, X)
    if kind == "jisg":
        params = _PARAMS[omega]
        _, y_hat = jisg_fit(Y, sai, adj, *params, max_iter=50)
        return _key(task), nmse_per_timestep(y_hat, X)
    # esss: its own greedy sampling set, same noise level
    S = select_sampling_set(L, M, k=4)
    noise_rng = np.random.RandomState([SEED, M, trial, omega, 1])
    z = X[S, :] + sigma * noise_rng.randn(M, K)
    return _key(task), nmse_per_timestep(esss_reconstruct(L, S, z, omega), X)


_PARAMS = {}


def _init(params):
    _PARAMS.update(params)


def _run(tasks, done, params):
    todo = [t for t in tasks if _key(t) not in done]
    if not todo:
        return
    with Pool(initializer=_init, initargs=(params,)) as pool:
        for key, val in pool.imap_unordered(_run_task, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}] {key}: {val}", flush=True)


def stats(vals):
    """mean, std, median and 95% bootstrap CI of the median over the trials"""
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), **median_with_ci(vals)}


def summarize(done, bsgsr_trials):
    summary = {"M_grid": M_GRID}
    for name in ("bsgsr_unknown", "bsgsr_true_topology"):
        summary[f"{name}_15"] = [stats([r[name] for r in bsgsr_trials if r["M"] == M]) for M in M_GRID]
    for kind in ("jisg", "esss"):
        for omega in OMEGAS:
            summary[f"{kind}_{omega}"] = [
                stats([done[_key((kind, omega, M, t))] for t in range(N_TRIALS)]) for M in M_GRID]
    return summary


VB_RESULTS = RESULTS_DIR / "fig3_vb_based_results.json"  # from experiment_fig3_vb_based.py
STSRGL_RESULTS = RESULTS_DIR / "stsrgl_comparison_results.json"
# median over trials: robust to the occasional diverging VB-based run (e.g. NMSE 25 in one trial)
STAT = "median"


def plot(summary):
    """Fig. 3: every curve simulated on the same trials. VB-based and STSRGL
    are added when their results files exist."""
    M_grid = summary["M_grid"]
    curves = [
        ("JISG($\\omega$=25)", summary["jisg_25"], "magenta", "v", "-"),
        ("JISG($\\omega$=15)", summary["jisg_15"], "red", "o", "-"),
    ]
    if VB_RESULTS.exists():
        with open(VB_RESULTS) as f:
            curves.append(("VB-based($\\omega$=15)", json.load(f)["summary"]["vb_based_15"], "blue", "^", "-"))
    if STSRGL_RESULTS.exists():  # same trials, from experiment_stsrgl.py
        with open(STSRGL_RESULTS) as f:
            st = json.load(f)["summary"]["iid"]["stsrgl"]
        curves.append(("STSRGL($\\omega$=15)", [{"median": m, "ci_low": c[0], "ci_high": c[1]}
                                                  for m, c in zip(st["nmse_median"], st["nmse_ci"])],
                       "tab:orange", "s", "--"))
    curves += [("BS-GSR($\\omega$=15)", summary["bsgsr_unknown_15"], "black", "v", "-"),
               ("BS-GSR, ground-truth topology($\\omega$=15)", summary["bsgsr_true_topology_15"], "purple", "*", "--")]
    plt.figure(figsize=(6.4, 4.8))
    shifts = np.linspace(-1.2, 1.2, len(curves))  # small horizontal offsets so that the error bars do not overlap
    for (label, stats_list, color, marker, style), dx in zip(curves, shifts):
        med, yerr = errorbar_args(stats_list)
        plt.errorbar(np.array(M_grid) + dx, med, yerr=yerr, color=color, marker=marker, linestyle=style,
                     label=label, capsize=2, elinewidth=0.8, markersize=4)
    plt.xlabel("Sample Size(M)")
    plt.ylabel("NMSE")
    plt.title("NMSE for graph signal recovery")
    plt.grid(True)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "fig3_signal_recovery.png", dpi=200)
    plt.close()


def main():
    out = RESULTS_DIR / "fig3_signal_recovery_results.json"
    if "--refresh-bsgsr" in sys.argv:
        # re-read the BS-GSR curves from ground_truth_topology_results.json (e.g. after
        # rerunning BS-GSR); the JISG/ESSS results of the same data are kept
        with open(out) as f:
            saved = json.load(f)
        with open(BSGSR_RESULTS) as f:
            bsgsr_trials = json.load(f)["trials"]
        for name in ("bsgsr_unknown", "bsgsr_true_topology"):
            saved["summary"][f"{name}_15"] = [
                stats(v) for v in ([r[name] for r in bsgsr_trials if r["M"] == M] for M in M_GRID)]
        with open(out, "w") as f:
            json.dump(saved, f, indent=2)
        plot(saved["summary"])
        return
    if "--plot-only" in sys.argv:
        with open(out) as f:
            plot(json.load(f)["summary"])
        return
    t0 = time.time()
    with open(BSGSR_RESULTS) as f:
        bsgsr_trials = json.load(f)["trials"]

    done = {}
    if CKPT.exists():
        with open(CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec["value"]
        print(f"Resuming: {len(done)} results already done")

    _run([("check", 15, M, t) for M in M_GRID for t in range(N_TRIALS)]
         + [("tune", omega, TUNE_M, 0) for omega in OMEGAS], done, {})
    for r in bsgsr_trials:
        assert abs(done[_key(("check", 15, r["M"], r["trial"]))] - r["zero_fill"]) < 1e-12, \
            "data differs from the stored BS-GSR run"
    params = {omega: tuple(done[_key(("tune", omega, TUNE_M, 0))]) for omega in OMEGAS}
    print("JISG (mu, lambda1, lambda2):", params)

    _run([(kind, omega, M, t) for kind in ("jisg", "esss") for omega in OMEGAS
          for M in M_GRID for t in range(N_TRIALS)], done, params)

    summary = summarize(done, bsgsr_trials)
    config = {"seed": SEED, "N": N, "K": K, "omegas": OMEGAS, "snr_db": SNR_DB, "n_trials": N_TRIALS,
              "n_nei": N_NEI, "jisg_params": {str(k): v for k, v in params.items()}}
    with open(out, "w") as f:
        json.dump({"config": config, "summary": summary}, f, indent=2)
    plot(summary)

    print(f"\n{'M':>4}" + "".join(f"{k:>24}" for k in summary if k != "M_grid"))
    for i, M in enumerate(M_GRID):
        print(f"{M:>4}" + "".join(f"{summary[k][i]['mean']:>24.4f}" for k in summary if k != "M_grid"))
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
