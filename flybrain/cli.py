"""Command-line interface: ``python -m flybrain ...``"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import neurons
from .connectome import load
from .model import FlyBrain, Params


def _ids(spec: str) -> list[int]:
    """A group name from flybrain.neurons, or comma-separated FlyWire IDs."""
    if spec.lower() in neurons.GROUPS:
        return list(neurons.GROUPS[spec.lower()])
    return [int(x) for x in spec.split(",") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="flybrain",
        description="Simulate the whole fruit fly brain (FlyWire connectome) as a spiking neural network.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="download (if needed) and describe the connectome")
    s.add_argument("--version", default="783", choices=["783", "630"])

    s = sub.add_parser("run", help="activate / silence neurons and record the brain's response")
    s.add_argument("--version", default="783", choices=["783", "630"], help="FlyWire connectome snapshot")
    s.add_argument("--activate", action="append", default=[], metavar="GROUP_OR_IDS[:HZ]",
                   help=f"neurons to drive, e.g. sugar:150 or 7205...,7205...:100; groups: {', '.join(neurons.GROUPS)}")
    s.add_argument("--silence", default="", metavar="GROUP_OR_IDS", help="neurons whose outputs are removed")
    s.add_argument("--duration", type=float, default=1000, help="trial length in ms (default 1000)")
    s.add_argument("--trials", type=int, default=30, help="number of trials (default 30)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--w-syn", type=float, default=Params.w_syn, help="mV per synapse")
    s.add_argument("--watch", default="mn9", metavar="GROUP_OR_IDS", help="neurons to report (default: mn9)")
    s.add_argument("--top", type=int, default=20, help="how many of the most active neurons to list")
    s.add_argument("--out", default="results", help="output directory")
    s.add_argument("--name", default=None, help="experiment name (used for file names)")
    s.add_argument("--plot", action="store_true", help="save a raster plot PNG")

    a = ap.parse_args(argv)
    t0 = time.time()
    c = load(a.version)
    print(c.summary())
    if a.cmd == "info":
        return 0

    activate = []
    for spec in a.activate:
        group, _, hz = spec.partition(":")
        activate.append((_ids(group), float(hz or 200)))
    silence = _ids(a.silence) if a.silence else []
    watch = _ids(a.watch) if a.watch else []

    brain = FlyBrain(c, Params(w_syn=a.w_syn))
    print(f"simulating {a.trials} x {a.duration:g} ms ...", flush=True)
    t1 = time.time()
    res = brain.run(activate=activate, silence=silence, duration_ms=a.duration, n_trials=a.trials, seed=a.seed)
    print(f"done in {time.time() - t1:.1f} s: {res.n_spikes:,} spikes, "
          f"{len(set(res.neurons.tolist())):,} neurons fired")

    rates = res.rates()
    rates.insert(1, "name", rates.flywire_id.map(lambda f: neurons.NAMES.get(int(f), "")))
    print(f"\nTop {a.top} most active neurons:")
    print(rates.head(a.top).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    for f in watch:
        if f in c:
            print(f"\n{neurons.NAMES.get(f, f)}: {res.rate_of(f):.1f} Hz")

    def slug(spec: str) -> str:
        group, _, hz = spec.partition(":")
        group = group if group.lower() in neurons.GROUPS else f"{len(_ids(group))}neurons"
        return f"{group}{hz or 200}Hz"

    name = a.name or ("_".join(slug(x) for x in a.activate) or "spontaneous")
    if a.silence:
        name += f"_silence-{slug(a.silence).removesuffix('200Hz')}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rates.to_csv(out / f"{name}_rates.csv", index=False)
    res.to_frame().to_parquet(out / f"{name}_spikes.parquet")
    print(f"\nwrote {out / (name + '_rates.csv')} and {out / (name + '_spikes.parquet')}")
    if a.plot:
        from .plot import activity_figure

        fig = activity_figure(res, title=f"Fly brain: {name}", highlight=watch)
        fig.savefig(out / f"{name}.png", dpi=150)
        print(f"wrote {out / (name + '.png')}")
    print(f"total {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
