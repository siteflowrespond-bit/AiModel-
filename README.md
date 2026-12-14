# flybrain: a neural network built from a real fly brain

This is a spiking neural network with the wiring of the **entire adult fruit fly
(*Drosophila melanogaster*) brain**. Each of its **138,639 neurons** is a simulated
nerve cell. Each of its **15 million connections** (54 million synapses) comes
from the [FlyWire](https://flywire.ai) connectome, which was mapped from
electron-microscopy images of a real fly brain.

The connectome is downloaded **from GitHub** on first use: from the public repository
[`philshiu/Drosophila_brain_model`](https://github.com/philshiu/Drosophila_brain_model),
which accompanies Shiu *et al.*, *"A Drosophila computational brain model reveals
sensorimotor processing"*, **Nature 2024**. This project re-implements that model
in plain NumPy/SciPy. It needs no Brian2 and no C compiler, simulates all trials in
parallel, and is checked against the paper's own published results.

```
taste neurons ──► ~400 recruited neurons in the brain ──► MN9 motor neuron
   (sugar)          (all wiring from the connectome)        (proboscis extension = feeding)
```

The main demonstration reproduces the paper's result. When the brain "tastes"
sugar (the 21 sugar-sensing taste neurons are activated), the activity spreads
through the wiring diagram and makes **MN9**, the motor neuron that extends the
fly's proboscis to feed, fire. No learning or fitting is involved: the behaviour
comes from the wiring alone.

## Quick start

```bash
git clone <this repo> && cd <this repo>
pip install -e .                    # numpy, scipy, pandas, pyarrow, matplotlib

# Feed the fly sugar: activate the sugar-sensing taste neurons at 200 Hz
python -m flybrain run --activate sugar:200 --plot
```

On first run this downloads about 105 MB of connectome data from GitHub into
`data/` and caches it. It then simulates 30 trials of 1 s of brain activity
(about 30 s on 4 CPU cores), prints the most active neurons, and reports the
firing rate of MN9:

```
FlyWire connectome v783: 138,639 neurons, 15,091,983 connections, 54,492,924 synapses
simulating 30 x 1000 ms ...
...
MN9 (left): 89.1 Hz
```

Files written to `results/`: the firing rates (CSV), every spike (parquet) and,
with `--plot`, a raster plot.

### More experiments

```bash
# Sugar + bitter: bitter taste suppresses the feeding motor neuron
python -m flybrain run --activate sugar:200 --activate bitter:200

# Silence the most strongly recruited sugar-pathway neuron and see MN9 drop
python -m flybrain run --activate sugar:200 --silence 720575940622695448

# Water-sensing neurons, the paper's original connectome snapshot, 10 trials
python -m flybrain run --activate water:200 --version 630 --trials 10

# Any neurons by FlyWire ID (comma separated), at any rate
python -m flybrain run --activate 720575940624963786,720575940630233916:150 --watch mn9

python -m flybrain info          # download + summary of the connectome
python -m flybrain run --help
```

Built-in neuron groups (`flybrain/neurons.py`): `sugar`, `bitter`, `water`,
`ir94e` (taste neurons of the right labellum) and `mn9`. Any neuron can be
addressed by its FlyWire ID; you can look neurons up in
[FlyWire Codex](https://codex.flywire.ai).

### From Python

```python
import flybrain as fb

brain = fb.FlyBrain(fb.load("783"))          # downloads from GitHub on first use
print(brain.connectome.summary())

res = brain.run(
    activate=[(fb.neurons.SUGAR_GRN_R, 200)],  # (neurons, Hz) pairs
    silence=[],                                 # neurons whose outputs are cut
    duration_ms=1000, n_trials=30, seed=0,
)
print(res.rates().head(20))                     # most active neurons
print(res.rate_of(fb.neurons.MN9_L))            # feeding motor neuron, Hz

brain.connectome.upstream(fb.neurons.MN9_L)     # strongest inputs to MN9
```

## The model

Every neuron is a leaky integrate-and-fire unit, with constants from the
*Drosophila* literature (see `flybrain/model.py`):

| | |
|---|---|
| membrane | `dv/dt = (v_0 − v + g) / t_mbr`, with `v_0 = −52 mV` and `t_mbr = 20 ms` |
| synapses | `dg/dt = −g / tau`, with `tau = 5 ms`; a presynaptic spike adds `±0.275 mV × (number of synapses)` after a 1.8 ms delay |
| spike | when `v > −45 mV`: reset to −52 mV, then refractory for 2.2 ms |
| sign | excitatory (acetylcholine) or inhibitory (GABA/glutamate), from the transmitter FlyWire predicts for each neuron |
| activation | Poisson spike trains at a chosen rate (like optogenetic stimulation) |
| silencing | all outgoing synapses of a neuron set to zero |

Implementation details:

* **Exact integration.** The linear ODE is solved exactly over each 0.1 ms step.
* **Event-driven synapses.** Spikes are sent through a sparse 138k × 138k weight
  matrix; only the neurons that spiked are touched.
* **Batched trials.** All trials share one state array, and the dense part of each
  step runs on several threads. One second of whole-brain activity takes about
  1 s of compute per trial, and much less per trial when many run in parallel.
* **Brian2-faithful refractoriness.** Brian2 ignores synaptic input that arrives
  during a neuron's refractory period. This was confirmed with Brian2 itself
  and is reproduced here, because it matters: without it, network activity comes
  out about 30% too high.

## Validation

`scripts/validate.py` repeats the paper's central experiment (sugar taste neurons
at 200 Hz, FlyWire v630, 30 trials) and compares every neuron's firing rate
with the spike data published by the original Brian2 model:

| | original model (Brian2) | this model |
|---|---|---|
| neurons active | 448 | 448 (442 in common) |
| firing-rate correlation, network-recruited neurons | | r = 1.000 (3 d.p.) |
| MN9 (feeding motor neuron) | 93.3 Hz | 92.4 Hz |
| overlap of the 50 most active neurons | | 50 / 50 |
| result | | **PASS** |

```bash
python scripts/validate.py
```

The unit tests (`pytest tests/`) check the simulator on small networks: the exact
PSP threshold against the analytic solution, synaptic delay, refractory period,
inhibition, silencing, seeding, and multi-threaded against single-threaded
results. They run in GitHub Actions on every push
(`.github/workflows/tests.yml`). The whole-brain validation can be started by hand
from the Actions tab.

## Project layout

```
flybrain/
  connectome.py   download from GitHub, load and cache the FlyWire wiring diagram
  model.py        the spiking network (FlyBrain, Params, Result)
  neurons.py      named neuron groups (taste neurons, MN9)
  plot.py         raster and firing-rate figure
  cli.py          `python -m flybrain ...`
scripts/validate.py   comparison with the original model's published output
tests/                unit tests
```

## Credits and licence

* Connectome: FlyWire Consortium. Dorkenwald *et al.*, *Nature* 634, 124–138 (2024);
  Schlegel *et al.*, *Nature* 634, 139–152 (2024). Neurotransmitter predictions:
  Eckstein *et al.*, *Cell* (2024).
* Model and processed connectivity files: Shiu *et al.*, *Nature* 634, 210–219 (2024),
  [github.com/philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model)
  (MIT licence, © 2023 Philip Shiu and Nico Spiller). Neuron IDs in
  `flybrain/neurons.py` come from that repository.
* This code: MIT licence (see `LICENSE`).

If you use this for research, please cite the papers above.
