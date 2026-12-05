# BS-GSR: Bayesian Spatiotemporal Graph Signal Recovery

Code for the paper

> Z. Sadeghigol, M. Taherihanjani, R. Torkamani, H. Zayyani, and A. Amini,
> **"Simultaneous Spatiotemporal Modeling of Graph Signals with Bayesian Markov Models"**,
> submitted to *Circuits, Systems, and Signal Processing*.

BS-GSR recovers a time-varying graph signal from incomplete, noisy observations
when the graph topology is unknown. Spatial dependencies are modeled by a Gaussian
Markov random field and temporal dependencies by a hidden Markov model over latent
regimes; the edge weights have a Weibull prior. The signal, the hidden states, the
transition matrix, the precisions, and the edge weights are estimated jointly by
structured mean-field variational Bayes (Algorithm 1 of the paper).

This repository contains the implementation of BS-GSR and of the competing methods,
the scripts that produce every experimental figure and table of the paper, and the
per-trial results of all experiments.

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/sadeghineda/BS-GSR.git
cd BS-GSR
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```python
import numpy as np
from gsr_vb.bsgsr_hmm import bsgsr_hmm

# Y:   (M, T) observations of M sampled vertices at T time instants
# sai: (M, N) sampling matrix (one 1 per row, at the sampled vertex)
W, X_hat, info = bsgsr_hmm(Y, sai, num_iter=30, R=2, k_w=0.5, lam_w=0.03)
# W:     (N, N) learned weighted adjacency matrix
# X_hat: (N, T) recovered graph signal
# info:  posterior of the transition matrix A, state marginals, and state precisions
```

See the docstring of `gsr_vb.bsgsr_hmm.bsgsr_hmm` for all options (number of states
`R`, candidate edges, prior on the edge weights, known topology). The edge update of
Algorithm 1 evaluates the effective resistances at the posterior means of the other
weights (Appendix A.8 of the paper); `logdet_mc=S` replaces this plug-in by a Monte
Carlo expectation over the edge posteriors, and `joint_mcmc=S` samples the joint
posterior of all edge weights (for small graphs).

## Repository structure

```
gsr_vb/
  bsgsr_hmm.py        BS-GSR (Algorithm 1 of the paper)
  bsgsr_state_graphs.py  BS-GSR with state-dependent graphs (Section 4.2)
  stsrgl.py           STSRGL (Javaheri et al., IEEE TSP 2024)
  jisg.py             JISG (Ioannidis, Shen & Giannakis, IEEE TSP 2019)
  vb_based.py         VB-based method (Torkamani & Zayyani, 2020)
  esss.py             ESSS sampling and reconstruction (Anis, Gadde & Ortega, IEEE TSP 2016)
  harary.py           k-regular Harary graphs (candidate neighborhoods)
  intel_lab_data.py   loader for the Intel Berkeley Research Lab data
  stats.py            bootstrap confidence intervals and Wilcoxon signed-rank tests
  experiment_*.py     experiments of Section 6 (see below)
  significance.py     significance tables of Appendix B
results/              per-trial results (*_checkpoint.jsonl) and summaries (*_results.json)
figures/              figures written by the experiment scripts
data/                 downloaded data sets (created on first use, not tracked)
```

## Reproducing the paper

Every experiment is a module that is run from the repository root. Each
(method, setting, trial) result is appended to a checkpoint file in `results/`, so an
interrupted run resumes where it stopped. Since the checkpoints of all experiments are
included, running a script recomputes its summary and figures from the stored
per-trial results; `--plot-only` redraws the figures from the stored summary. To
recompute an experiment from scratch, delete its checkpoint (and summary) file first.

| Paper | Command | Output |
|---|---|---|
| Table 4 (Section 5) | `python -m gsr_vb.experiment_bic` | `results/bic_results.json` |
| Table 5 | `python -m gsr_vb.experiment_ground_truth_topology` | `results/ground_truth_topology_results.json` |
| Fig. 3 | `python -m gsr_vb.experiment_fig3_vb_based`<br>`python -m gsr_vb.experiment_fig3_signal_recovery` | `figures/fig3_signal_recovery.png` |
| Fig. 4 | `python -m gsr_vb.experiment_topology` | `figures/topology_recovery.png` |
| Figs. 5, 6 | `python -m gsr_vb.experiment_failure_cases` | `figures/failure_noise.png`, `figures/failure_sparse.png` |
| Tables 6, 7, Fig. 7 | `python -m gsr_vb.experiment_hmm_temporal`<br>`python -m gsr_vb.experiment_hmm_temporal hard` | `figures/hmm_ablation.png`, `results/hmm_temporal*_results.json` |
| Figs. 8, 9 | `python -m gsr_vb.experiment_ablation` | `figures/ablation_prior.png`, `figures/ablation_R.png` |
| Table 8 | `python -m gsr_vb.experiment_plugin` | `results/plugin_results.json` |
| Table 9 | `python -m gsr_vb.experiment_state_graphs` | `results/state_graphs_results.json` |
| Table 10, Fig. 10 | `python -m gsr_vb.experiment_stsrgl` | `figures/stsrgl_comparison.png`, `results/stsrgl_comparison_results.json` |
| Tables 11, 15 | `python -m gsr_vb.experiment_unobserved` | `results/unobserved_results.json` |
| Table 12 | `python -m gsr_vb.experiment_graph_families` | `results/graph_families_results.json` |
| Fig. 11 | `python -m gsr_vb.experiment_pemsd7` | `figures/pemsd7.png`, `results/pemsd7_results.json` |
| Table 13 | `python -m gsr_vb.experiment_electricity` | `results/electricity_results.json` |
| Table 14 | `python -m gsr_vb.experiment_finance` | `results/finance_results.json` |
| Tables 17, 18 | `python -m gsr_vb.experiment_complexity` | `results/complexity_results.json` |
| Table 19 | `python -m gsr_vb.experiment_tradeoff` | `results/tradeoff_results.json` |
| Table 20 | `python -m gsr_vb.experiment_logdet` | `results/logdet_results.json` |
| Table 21 | `python -m gsr_vb.experiment_small_graph` | `results/small_graph_results.json` |
| Appendix A.8 (triangle check) | `python -m gsr_vb.experiment_triangle` | printed |
| Tables 22, 23 | `python -m gsr_vb.significance` | `results/significance_tables.tex` |

Several experiments reuse the results or the tuned hyperparameters of others on the
same trials. When recomputing from scratch, use this order:

```bash
python -m gsr_vb.experiment_ground_truth_topology
python -m gsr_vb.experiment_fig3_vb_based
python -m gsr_vb.experiment_fig3_signal_recovery
python -m gsr_vb.experiment_stsrgl
python -m gsr_vb.experiment_fig3_signal_recovery --plot-only   # adds the STSRGL curve to Fig. 3
python -m gsr_vb.experiment_topology
python -m gsr_vb.experiment_complexity
python -m gsr_vb.experiment_failure_cases
python -m gsr_vb.experiment_hmm_temporal
python -m gsr_vb.experiment_hmm_temporal hard
python -m gsr_vb.experiment_ablation
python -m gsr_vb.experiment_pemsd7
python -m gsr_vb.significance
python -m gsr_vb.experiment_plugin
python -m gsr_vb.experiment_state_graphs
python -m gsr_vb.experiment_graph_families
python -m gsr_vb.experiment_electricity
python -m gsr_vb.experiment_finance
python -m gsr_vb.experiment_tradeoff
python -m gsr_vb.experiment_logdet
python -m gsr_vb.experiment_unobserved   # uses the tuned STSRGL parameters of experiment_stsrgl
python -m gsr_vb.experiment_bic
python -m gsr_vb.experiment_small_graph
python -m gsr_vb.experiment_triangle
```

**Data.** The synthetic data are generated from fixed random seeds. The real data are
downloaded automatically on first use into `data/`: the
[Intel Berkeley Research Lab](https://db.csail.mit.edu/labdata/labdata.html)
temperatures, the [PeMSD7(M)](https://github.com/VeritasYin/STGCN_IJCAI-18) traffic
speeds, the hourly electricity load of the ENTSO-E transparency platform as released by
[Open Power System Data](https://data.open-power-system-data.org/time_series/2020-10-06/),
and the daily returns of the 49 industry portfolios of the
[Kenneth French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

**Run time.** The experiments use all CPU cores (one trial per process, single-threaded
linear algebra). Recomputing them from scratch is computationally demanding, mainly
because of the hyperparameter selection and of the slower competing methods (see
Table 17 of the paper for the running time per trial). The PeMSD7 experiment uses 6
processes with about 0.7 GB of memory each.

## License

Copyright (c) 2026 the authors. All rights reserved; see [LICENSE](LICENSE). The code
is provided for peer review and for reproducing the results of the paper.
