"""Loader for the real Intel Berkeley Research Lab sensor dataset.

Source: https://db.csail.mit.edu/labdata/labdata.html (Bodik, Hong, Guestrin,
Madden, Paskin, Thibaux, 2004). Downloads and caches three files under
``data/intel_lab/``: the raw temperature/humidity/light/voltage log
(``data.txt.gz``), sensor coordinates (``mote_locs.txt``), and aggregate
pairwise link-success probabilities (``connectivity.txt``).

Two of the 54 deployed motes (ids 5 and 15) have essentially no usable
readings in the public data release (35 and 1981 total readings across the
whole ~5-week deployment, versus tens of thousands for every other mote), so
they are excluded. A third (id 27) has no measured link exceeding the 0.5
success-probability threshold to any other node -- it is topologically
isolated in the real ground-truth graph, which would fundamentally handicap
only the known-topology (ESSS) baseline whenever it isn't directly sampled,
regardless of algorithm quality -- so it is excluded as well. The real,
usable network here has N=51 nodes. A single ~8.3-hour window (2004-03-01,
02:35-10:55, 5-minute bins) was found to have only a handful of missing
cells across the remaining 51 motes -- these are filled by short linear
interpolation.
"""
import gzip
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://db.csail.mit.edu/labdata"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "intel_lab"

EXCLUDED_MOTES = (5, 15, 27)  # 5, 15: negligible readings; 27: topologically isolated
N_TOTAL_MOTES = 54
WINDOW_START = pd.Timestamp("2004-03-01 02:35:00")
BIN_FREQ = "5min"
K_MAX = 100
INTERP_LIMIT = 4  # max consecutive missing bins to bridge via interpolation


def _download(filename: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / filename
    if not dest.exists():
        urllib.request.urlretrieve(f"{BASE_URL}/{filename}", dest)
    return dest


def _ensure_files():
    return {
        "data": _download("data.txt.gz"),
        "mote_locs": _download("mote_locs.txt"),
        "connectivity": _download("connectivity.txt"),
    }


def mote_ids():
    """The N=51 usable mote ids, in ascending order (used consistently as the
    row/column ordering for both the signal matrix and the graph)."""
    return [m for m in range(1, N_TOTAL_MOTES + 1) if m not in EXCLUDED_MOTES]


def load_mote_locations():
    """Return dict {mote_id: (x, y)} in meters, for the kept motes."""
    paths = _ensure_files()
    locs = {}
    with open(paths["mote_locs"], "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            mid, x, y = int(parts[0]), float(parts[1]), float(parts[2])
            if mid in mote_ids():
                locs[mid] = (x, y)
    return locs


def load_ground_truth_graph(threshold: float = 0.5):
    """Build the real, measured ground-truth graph from connectivity.txt.

    connectivity.txt gives directed, asymmetric link-success probabilities
    (sender id, receiver id, probability). We symmetrize by averaging both
    directions and threshold at ``threshold`` to obtain a binary adjacency,
    consistent with treating this as the true (unknown-to-the-algorithms)
    topology for the ESSS known-topology baseline.

    Returns (W_true, L_true) as (N, N) arrays ordered by ``mote_ids()``.
    """
    paths = _ensure_files()
    ids = mote_ids()
    index = {m: i for i, m in enumerate(ids)}
    N = len(ids)
    P = np.zeros((N, N))
    with open(paths["connectivity"], "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            sender, receiver, prob = int(parts[0]), int(parts[1]), float(parts[2])
            if sender in index and receiver in index and sender != receiver:
                P[index[sender], index[receiver]] = prob

    P_sym = 0.5 * (P + P.T)
    W_true = (P_sym >= threshold).astype(float)
    np.fill_diagonal(W_true, 0.0)
    L_true = np.diag(W_true.sum(axis=1)) - W_true
    return W_true, L_true


def _load_clean_readings() -> pd.DataFrame:
    paths = _ensure_files()
    cols = ["date", "time", "epoch", "moteid", "temperature", "humidity", "light", "voltage"]
    df = pd.read_csv(
        paths["data"], sep=r"\s+", header=None, names=cols, engine="python",
        on_bad_lines="skip", compression="gzip",
    )
    df["moteid"] = pd.to_numeric(df["moteid"], errors="coerce")
    df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
    df = df.dropna(subset=["moteid", "temperature", "date", "time"])
    df = df[(df["moteid"] >= 1) & (df["moteid"] <= N_TOTAL_MOTES)]
    df["moteid"] = df["moteid"].astype(int)
    df = df[df["moteid"].isin(mote_ids())]
    # a handful of readings are sensor glitches wildly outside any plausible
    # indoor temperature; drop them rather than the whole mote.
    df = df[(df["temperature"] >= -5) & (df["temperature"] <= 50)]
    df["timestamp"] = pd.to_datetime(df["date"] + " " + df["time"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df = df.drop_duplicates(subset=["moteid", "timestamp"])
    return df


def load_temperature_matrix(K: int = K_MAX) -> np.ndarray:
    """Return the (N, K) real temperature matrix for the first K samples of
    the canonical dense window (see module docstring), ordered by mote_ids().
    """
    if K > K_MAX:
        raise ValueError(f"K={K} exceeds the validated dense window length ({K_MAX})")
    df = _load_clean_readings()
    ids = mote_ids()

    window_end = WINDOW_START + pd.Timedelta(minutes=5 * K_MAX)
    day_df = df[(df["timestamp"] >= WINDOW_START) & (df["timestamp"] < window_end)]
    pivot = day_df.pivot_table(index="timestamp", columns="moteid", values="temperature")
    grid = pd.date_range(WINDOW_START, periods=K_MAX, freq=BIN_FREQ)
    resampled = pivot.resample(BIN_FREQ).mean().reindex(grid)[ids]

    resampled = resampled.interpolate(method="linear", limit=INTERP_LIMIT, axis=0)
    resampled = resampled.ffill().bfill()  # cover any edge gaps beyond the limit

    theta = resampled.to_numpy().T  # (N, K_MAX)
    if np.isnan(theta).any():
        raise RuntimeError("Unfilled gaps remain in the Intel Lab temperature window")
    return theta[:, :K]


if __name__ == "__main__":
    W_true, L_true = load_ground_truth_graph()
    theta = load_temperature_matrix(K_MAX)
    print("N =", len(mote_ids()))
    print("W_true edges:", int(W_true.sum() / 2))
    print("theta shape:", theta.shape, "range:", theta.min(), theta.max())
