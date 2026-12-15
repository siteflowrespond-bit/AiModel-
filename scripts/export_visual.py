"""Run the taste experiments and export the data behind docs/index.html.

    python scripts/export_visual.py            # writes docs/visual_data.json

Simulates FlyWire v783 under three conditions (sugar; sugar + bitter; sugar with
the most strongly recruited central neuron silenced), picks the most active
neurons of the sugar pathway, lays them out by synaptic distance from the sugar
taste neurons, and stores their connections, firing rates and the spikes of
one trial.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flybrain as fb  # noqa: E402

N_TRIALS = 10
DURATION = 1000.0
N_RECRUITED = 60
MAX_EDGES = 320


def hops_from(W: sp.csr_matrix, sources: np.ndarray, max_hops: int = 8) -> np.ndarray:
    """Shortest synaptic path length (in hops) from any source neuron."""
    n = W.shape[0]
    dist = np.full(n, -1, np.int64)
    dist[sources] = 0
    frontier = sources
    A = (W != 0).tocsr()
    for h in range(1, max_hops + 1):
        nxt = np.unique(A[frontier].indices)
        nxt = nxt[dist[nxt] < 0]
        if not len(nxt):
            break
        dist[nxt] = h
        frontier = nxt
    return dist


def main() -> int:
    c = fb.load("783")
    brain = fb.FlyBrain(c)
    sugar, bitter = fb.neurons.SUGAR_GRN_R, fb.neurons.BITTER_GRN_R
    kw = dict(duration_ms=DURATION, n_trials=N_TRIALS, seed=0)

    res_sugar = brain.run(activate=[(sugar, 200)], **kw)
    r_sugar = res_sugar.rates()
    sugar_idx = c.index_of(sugar)
    mn9 = fb.neurons.MN9_L

    recruited = r_sugar[~r_sugar.stimulated & (r_sugar.flywire_id != mn9)]

    # find the single neuron whose silencing lowers MN9 the most: screen the most
    # active recruited neurons and the active neurons that excite MN9 directly
    up = c.upstream(mn9, top=200)
    active = set(recruited.flywire_id.head(150))
    direct = [int(f) for f, w in zip(up.flywire_id, up.weight) if w > 0 and f in active][:10]
    candidates = list(dict.fromkeys(direct + [int(f) for f in recruited.flywire_id.head(12)]))
    screen = {
        f: brain.run(activate=[(sugar, 200)], silence=[f], duration_ms=DURATION, n_trials=4, seed=1).rate_of(mn9)
        for f in candidates
    }
    silence_target = min(screen, key=screen.get)
    print("silencing screen (MN9 Hz):", {str(k)[-6:]: round(v, 1) for k, v in sorted(screen.items(), key=lambda x: x[1])})

    res_bitter = brain.run(activate=[(sugar, 200), (bitter, 200)], **kw)
    res_silenced = brain.run(activate=[(sugar, 200)], silence=[silence_target], **kw)
    scenarios = {
        "sugar": ("Sugar", res_sugar),
        "bitter": ("Sugar + bitter", res_bitter),
        "silenced": ("Sugar, one neuron silenced", res_silenced),
    }

    # neurons to draw: sugar taste neurons, top recruited neurons, MN9
    chosen = (
        list(sugar_idx)
        + list(c.index_of(recruited.flywire_id.head(N_RECRUITED)))
        + list(c.index_of([silence_target]))
        + list(c.index_of([mn9]))
    )
    chosen = np.array(list(dict.fromkeys(int(i) for i in chosen)))
    hop = hops_from(c.weights, sugar_idx)[chosen]
    pos = {int(i): k for k, i in enumerate(chosen)}

    # connections among the chosen neurons, strongest first
    sub = c.weights[chosen][:, chosen].tocoo()
    order = np.argsort(-np.abs(sub.data))
    # always keep every input to MN9, then the strongest others
    keep = [k for k in order if chosen[sub.col[k]] == c.index_of([mn9])[0]]
    keep += [k for k in order if k not in set(keep)][: MAX_EDGES - len(keep)]
    edges = [[int(sub.row[k]), int(sub.col[k]), int(sub.data[k])] for k in keep]

    def rates_of(res):
        cnt = res.counts()[:, chosen] / (res.duration_ms / 1000)
        return [round(float(x), 1) for x in cnt.mean(0)]

    def spikes_of(res, trial=0):
        m = (res.trials == trial) & np.isin(res.neurons, chosen)
        out = [[] for _ in chosen]
        for t, n in zip(res.times_ms[m], res.neurons[m]):
            out[pos[int(n)]].append(int(round(t * 10)))  # 0.1 ms units
        return out

    names = fb.neurons.NAMES
    out = {
        "connectome": {
            "version": c.version,
            "neurons": c.n_neurons,
            "connections": c.n_connections,
            "synapses": c.n_synapses,
        },
        "trials": N_TRIALS,
        "duration_ms": DURATION,
        "silenced": str(silence_target),
        "neurons": [
            {
                "id": str(int(c.flywire_ids[i])),
                "name": names.get(int(c.flywire_ids[i]), ""),
                "kind": "sugar" if i in set(sugar_idx) else ("mn9" if c.flywire_ids[i] == mn9 else "brain"),
                "hop": int(h),
                "exc": bool((c.weights[i].data > 0).sum() >= (c.weights[i].data < 0).sum()),
            }
            for i, h in zip(chosen, hop)
        ],
        "edges": edges,
        "scenarios": {
            k: {
                "label": label,
                "rates": rates_of(res),
                "spikes": spikes_of(res),
                "mn9": round(res.rate_of(mn9), 1),
                "active": int(len(np.unique(res.neurons))),
                "total_spikes": int(res.n_spikes),
            }
            for k, (label, res) in scenarios.items()
        },
    }
    path = Path(__file__).resolve().parent.parent / "docs" / "visual_data.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")
    for k, s in out["scenarios"].items():
        print(f"{s['label']:30s} MN9 {s['mn9']:6.1f} Hz   active neurons {s['active']:5d}")
    print("silenced:", silence_target, " hops:", sorted(set(n["hop"] for n in out["neurons"])), " edges:", len(edges))
    return 0


if __name__ == "__main__":
    sys.exit(main())
