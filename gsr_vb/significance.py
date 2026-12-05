"""Statistical significance tables of Appendix B (Tables 22 and 23).

Collects the per-trial results of all experiments (every method processed the
same 20 Monte-Carlo trials) and writes LaTeX tables with the median NMSE,
its 95% bootstrap confidence interval, and the p-value of a two-sided
Wilcoxon signed-rank test of BS-GSR against each competitor:

  results/significance_tables.tex
  results/significance_results.json

Run after the experiments: python -m gsr_vb.significance
"""
import json

import numpy as np

from gsr_vb.experiment_ground_truth_topology import FIGURE_DIR, M_GRID, N_TRIALS, RESULTS_DIR
from gsr_vb.stats import median_ci, paired_test


def load_jsonl(name):
    out = {}
    with open(RESULTS_DIR / name) as f:
        for line in f:
            rec = json.loads(line)
            out[rec["key"]] = rec["value"]
    return out


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def cell(test):
    """p-value with the direction of the difference: + BS-GSR better, - worse (median over trials)."""
    sign = "+" if test["median_diff"] > 0 else ("$-$" if test["median_diff"] < 0 else "")
    return f"{fmt_p(test['p'])}\\,({sign})"


def fig3_tables():
    """Signal NMSE and edge-detection AUC on the data of Fig. 3."""
    gt = json.load(open(RESULTS_DIR / "ground_truth_topology_results.json"))["trials"]
    fig3 = load_jsonl("fig3_checkpoint.jsonl")
    vb = load_jsonl("fig3_vb_based_checkpoint.jsonl")
    st = load_jsonl("stsrgl_checkpoint.jsonl")
    st_params = json.load(open(RESULTS_DIR / "stsrgl_comparison_results.json"))["summary"]["iid"]["stsrgl_params"]
    st_key = json.dumps(st_params, sort_keys=True)
    topo = load_jsonl("topology_checkpoint.jsonl")

    def bs(M, field):
        return [r[field] for r in sorted((r for r in gt if r["M"] == M), key=lambda r: r["trial"])]

    res = {"signal": [], "auc": []}
    for M in M_GRID:
        b = bs(M, "bsgsr_unknown")
        comp = {"STSRGL": [st[f"run|iid|stsrgl|{M}|{t}|{st_key}"]["nmse"] for t in range(N_TRIALS)],
                "JISG": [fig3[f"jisg|15|{M}|{t}"] for t in range(N_TRIALS)],
                "VB-based": [vb[f"{M}|{t}"] for t in range(N_TRIALS)]}
        res["signal"].append({"M": M, "median": float(np.median(b)), "ci": median_ci(b),
                              "tests": {k: paired_test(b, v) for k, v in comp.items()},
                              "medians": {k: float(np.median(v)) for k, v in comp.items()}})
        a = bs(M, "auc")
        comp = {k: [topo[f"{m}|{M}|{t}"]["auc"] for t in range(N_TRIALS)]
                for k, m in (("STSRGL", "stsrgl"), ("JISG", "jisg"), ("VB-based", "vb_based"))}
        res["auc"].append({"M": M, "median": float(np.median(a)), "ci": median_ci(a),
                           "tests": {k: paired_test(a, v, lower_is_better=False) for k, v in comp.items()},
                           "medians": {k: float(np.median(v)) for k, v in comp.items()}})
    return res


def failure_tables():
    s = json.load(open(RESULTS_DIR / "failure_cases_results.json"))["summary"]
    return {sc: {"values": s[sc]["values"], "bsgsr": s[sc]["bsgsr_unknown"],
                 "tests": s[sc]["tests"], "jisg": s[sc]["jisg"], "vb_based": s[sc]["vb_based"]}
            for sc in ("noise", "sparse")}


def latex(res, fail):
    names = ("STSRGL", "JISG", "VB-based")
    lines = [r"\begin{table}[h]", r"\centering",
             r"\caption{\textcolor{revnavy}{Data of Fig.~\ref{fig:signal_recovery} ($20$ trials): median NMSE of BS-GSR with its $95\%$ bootstrap confidence interval, and, for each competitor, its median NMSE and the $p$-value of a two-sided Wilcoxon signed-rank test of the paired per-trial differences; (+): BS-GSR has the lower median paired error, ($-$): the competitor. Lower block: the same for the edge-detection AUC of Fig.~\ref{fig:laplacian_recovery} (+: BS-GSR higher).}}",
             r"\label{tab:sig_fig3}", r"\color{revnavy}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{|c|c|cc|cc|cc|}", r"\hline",
             r"$M$ & \textbf{BS-GSR} [95\% CI] & \multicolumn{2}{c|}{\textbf{STSRGL}} & \multicolumn{2}{c|}{\textbf{JISG}} & \multicolumn{2}{c|}{\textbf{VB-based}} \\",
             r" & & median & $p$ & median & $p$ & median & $p$ \\", r"\hline",
             r"\multicolumn{8}{|l|}{\textit{Signal NMSE}} \\", r"\hline"]
    for block in ("signal", "auc"):
        if block == "auc":
            lines += [r"\hline", r"\multicolumn{8}{|l|}{\textit{Edge-detection AUC}} \\", r"\hline"]
        for r in res[block]:
            row = f"{r['M']} & {r['median']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"
            for n in names:
                row += f" & {r['medians'][n]:.3f} & {cell(r['tests'][n])}"
            lines.append(row + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\color{black}", r"\end{table}", ""]

    lines += [r"\begin{table}[h]", r"\centering",
              r"\caption{\textcolor{revnavy}{Challenging regimes of Figs.~\ref{fig:failure_noise} and \ref{fig:failure_sparse} ($20$ trials): median NMSE of BS-GSR with its $95\%$ bootstrap confidence interval, and the $p$-values of two-sided Wilcoxon signed-rank tests against JISG and the VB-based method; (+)/($-$) as in Table~\ref{tab:sig_fig3}.}}",
              r"\label{tab:sig_fail}", r"\color{revnavy}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
              r"\begin{tabular}{|c|c|cc|cc|}", r"\hline",
              r"Setting & \textbf{BS-GSR} [95\% CI] & \multicolumn{2}{c|}{\textbf{JISG}} & \multicolumn{2}{c|}{\textbf{VB-based}} \\",
              r" & & median & $p$ & median & $p$ \\", r"\hline"]
    for sc, unit in (("noise", "~dB"), ("sparse", "\\%")):
        f = fail[sc]
        for i, v in enumerate(f["values"]):
            b = f["bsgsr"][i]
            row = f"{v}{unit} & {b['median']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]"
            for c in ("jisg", "vb_based"):
                row += f" & {f[c][i]['median']:.3f} & {cell(f['tests'][c][i])}"
            lines.append(row + r" \\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\color{black}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    res = fig3_tables()
    fail = failure_tables()
    with open(RESULTS_DIR / "significance_results.json", "w") as f:
        json.dump({"fig3": res}, f, indent=2)
    tex = latex(res, fail)
    with open(RESULTS_DIR / "significance_tables.tex", "w", encoding="utf-8") as f:
        f.write("% generated by python -m gsr_vb.significance -- do not edit by hand\n" + tex)
    for block in ("signal", "auc"):
        print(block)
        for r in res[block]:
            print(f"  M={r['M']}: BS-GSR {r['median']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}]  "
                  + "  ".join(f"{k} {r['medians'][k]:.3f} p={t['p']:.4f} better={t['better_frac']:.2f}"
                              for k, t in r["tests"].items()))


if __name__ == "__main__":
    main()
