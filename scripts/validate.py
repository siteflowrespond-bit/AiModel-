"""Check this simulator against the published output of the original model.

The GitHub repo of Shiu et al. (2024) includes spike data from their Brian2
simulation of the paper's central experiment: the 21 sugar-sensing taste
neurons are driven at 200 Hz (FlyWire v630, 30 trials x 1 s). We run the same
experiment here and compare the firing rate of every neuron.

    python scripts/validate.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flybrain as fb  # noqa: E402
from flybrain.connectome import DEFAULT_DATA_DIR, RAW_URL  # noqa: E402

REF_FILE = "results/example/sugarR.parquet"


def reference_rates() -> pd.Series:
    path = DEFAULT_DATA_DIR / "reference_sugarR_200Hz_v630.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RAW_URL.format(file=REF_FILE), path)
    df = pd.read_parquet(path)
    n_trials = df.trial.nunique()
    return df.groupby("flywire_id").size() / n_trials / 1.0  # spikes per second


def main() -> int:
    ref = reference_rates()
    c = fb.load("630")
    res = fb.FlyBrain(c).run(activate=[(fb.neurons.SUGAR_GRN_R, 200)], duration_ms=1000, n_trials=30, seed=1)
    ours = res.rates().set_index("flywire_id").rate_hz

    ids = ref.index.union(ours.index)
    r, o = ref.reindex(ids, fill_value=0), ours.reindex(ids, fill_value=0)
    recruited = ~np.isin(ids, fb.neurons.SUGAR_GRN_R)  # neurons driven only through the network
    corr = np.corrcoef(r[recruited], o[recruited])[0, 1]
    both = ((r > 0) & (o > 0)).sum()
    mn9 = fb.neurons.MN9_L

    print(f"neurons active   original: {(r > 0).sum()}   this model: {(o > 0).sum()}   both: {both}")
    print(f"rate correlation over network-recruited neurons: r = {corr:.3f}")
    print(f"MN9 (feeding motor neuron)   original: {r.get(mn9, 0):.1f} Hz   this model: {o.get(mn9, 0):.1f} Hz")
    top_ref = set(r.sort_values(ascending=False).index[:50])
    top_our = set(o.sort_values(ascending=False).index[:50])
    print(f"overlap of the 50 most active neurons: {len(top_ref & top_our)}/50")
    ok = corr > 0.9 and abs(r.get(mn9, 0) - o.get(mn9, 0)) < 0.15 * max(r.get(mn9, 0), 1)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
