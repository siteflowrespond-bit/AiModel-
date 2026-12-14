"""Figures for simulation results."""

from __future__ import annotations

import numpy as np

from .model import Result
from .neurons import NAMES


def activity_figure(res: Result, title: str = "", top: int = 25, trial: int = 0, highlight=()):
    """Raster plot of the most active neurons in one trial, plus their mean firing rates."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rates = res.rates().head(top)
    ids = rates.flywire_id.to_numpy()
    highlight = set(int(h) for h in highlight)
    idx = res.connectome.index_of(ids, missing="ignore")
    row = {int(i): r for r, i in enumerate(idx)}

    def label(f):
        return NAMES.get(int(f), str(int(f)))

    def color(f, stim):
        if int(f) in highlight:
            return "#c2410c"
        return "#2563eb" if stim else "#334155"

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(13, 0.28 * top + 1.6), gridspec_kw={"width_ratios": [3, 1.2]}, sharey=True
    )
    m = (res.trials == trial) & np.isin(res.neurons, idx)
    ys = np.array([row[int(n)] for n in res.neurons[m]])
    cols = [color(res.connectome.flywire_ids[n], s) for n, s in
            zip(res.neurons[m], np.isin(res.neurons[m], res.stimulated))]
    ax0.scatter(res.times_ms[m], ys, s=5, marker="|", c=cols, linewidths=1)
    ax0.set_xlim(0, res.duration_ms)
    ax0.set_xlabel("time (ms)")
    ax0.set_yticks(range(len(ids)))
    ax0.set_yticklabels([label(f) for f in ids], fontsize=7)
    ax0.invert_yaxis()
    ax0.set_title(f"spikes, trial {trial + 1}", fontsize=10, loc="left")

    ax1.barh(range(len(ids)), rates.rate_hz, xerr=rates.std_hz,
             color=[color(f, s) for f, s in zip(ids, rates.stimulated)], error_kw={"lw": 0.6})
    ax1.set_xlabel(f"mean rate (Hz), {res.n_trials} trials")
    for ax in (ax0, ax1):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title or "Fly brain activity", x=0.01, ha="left", fontsize=12)
    fig.text(0.99, 0.005, "blue: stimulated   orange: highlighted   grey: recruited by the network",
             ha="right", fontsize=7, color="#475569")
    fig.tight_layout()
    return fig
