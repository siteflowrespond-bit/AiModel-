"""Spiking model of the whole fly brain.

Every neuron in the connectome is a leaky integrate-and-fire (LIF) unit and
every connection is a synapse with the strength given by the wiring diagram.
The equations and constants follow Shiu et al., Nature 2024 (originally
implemented with the Brian2 simulator); this module is a pure NumPy/SciPy
re-implementation that simulates many trials at once.

Per neuron::

    dv/dt = (v_0 - v + g) / t_mbr        membrane potential
    dg/dt = -g / tau                      synaptic conductance (as a voltage)

    v > v_th  ->  spike, then v = v_rst, g = 0, refractory for t_rfc

A spike in neuron ``i`` adds ``w_syn * W[i, j]`` to ``g`` of neuron ``j``
after a delay of ``t_dly``. During the refractory period a neuron is clamped
at its reset state and synaptic input reaching it is discarded, which is how
Brian2 treats variables flagged ``(unless refractory)``. ``W[i, j]`` is the signed synapse count from the
connectome. Stimulated ("activated") neurons receive Poisson input strong
enough that each Poisson event triggers a spike, which mimics optogenetic
activation. Silenced neurons have all outgoing synapses set to zero.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .connectome import Connectome


@dataclass(frozen=True)
class Params:
    """Model constants (milliseconds, millivolts, hertz)."""

    dt: float = 0.1          # integration time step
    v_0: float = -52.0       # resting potential           (Kakaria & de Bivort 2017)
    v_rst: float = -52.0     # reset potential after spike
    v_th: float = -45.0      # spike threshold
    t_mbr: float = 20.0      # membrane time constant
    tau: float = 5.0         # synaptic time constant       (Jürgensen et al. 2021)
    t_rfc: float = 2.2       # refractory period            (Lazar et al. 2021)
    t_dly: float = 1.8       # synaptic delay               (Paul et al. 2015)
    w_syn: float = 0.275     # mV per synapse (the model's one free parameter)
    f_poi: float = 250.0     # Poisson input strength, in units of w_syn

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


@dataclass
class Result:
    """Spikes produced by a simulation."""

    connectome: Connectome
    duration_ms: float
    n_trials: int
    times_ms: np.ndarray       # spike time of each spike
    trials: np.ndarray         # trial of each spike
    neurons: np.ndarray        # model index of each spiking neuron
    stimulated: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    silenced: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    @property
    def n_spikes(self) -> int:
        return len(self.times_ms)

    def counts(self) -> np.ndarray:
        """Spike counts, shape ``(n_trials, n_neurons)`` (dense)."""
        c = np.zeros((self.n_trials, self.connectome.n_neurons), np.int32)
        np.add.at(c, (self.trials, self.neurons), 1)
        return c

    def rates(self, active_only: bool = True) -> pd.DataFrame:
        """Mean and standard deviation (across trials) of each neuron's firing rate in Hz."""
        n = self.connectome.n_neurons
        idx = np.unique(self.neurons) if active_only else np.arange(n)
        pos = np.full(n, -1, np.int64)
        pos[idx] = np.arange(len(idx))
        c = np.zeros((self.n_trials, len(idx)), np.int32)
        np.add.at(c, (self.trials, pos[self.neurons]), 1)
        r = c / (self.duration_ms / 1000.0)
        stim = np.isin(idx, self.stimulated)
        df = pd.DataFrame(
            {
                "flywire_id": self.connectome.flywire_ids[idx],
                "rate_hz": r.mean(0),
                "std_hz": r.std(0),
                "stimulated": stim,
            }
        )
        return df.sort_values("rate_hz", ascending=False, kind="stable").reset_index(drop=True)

    def rate_of(self, flywire_id) -> float:
        """Mean firing rate (Hz) of one neuron."""
        i = self.connectome.index_of([flywire_id], missing="raise")[0]
        return float((self.neurons == i).sum() / self.n_trials / (self.duration_ms / 1000.0))

    def to_frame(self) -> pd.DataFrame:
        """One row per spike: time (ms), trial, FlyWire ID."""
        return pd.DataFrame(
            {"t_ms": self.times_ms, "trial": self.trials, "flywire_id": self.connectome.flywire_ids[self.neurons]}
        )


class FlyBrain:
    """A spiking neural network with the wiring of the adult *Drosophila* brain.

    Example
    -------
    >>> from flybrain import FlyBrain, load, neurons
    >>> brain = FlyBrain(load("783"))
    >>> res = brain.run(activate=[(neurons.SUGAR_GRN_R, 200)], duration_ms=1000, n_trials=10)
    >>> res.rate_of(neurons.MN9_L)   # proboscis-extension motor neuron fires
    """

    def __init__(self, connectome: Connectome, params: Params | None = None, n_threads: int | None = None):
        self.connectome = connectome
        self.params = params or Params()
        self.n_threads = n_threads or min(8, os.cpu_count() or 1)

    # ------------------------------------------------------------------ run
    def run(
        self,
        activate: Sequence[tuple[Iterable[int], float]] = (),
        silence: Iterable[int] = (),
        duration_ms: float = 1000.0,
        n_trials: int = 30,
        seed: int | None = None,
        by_index: bool = False,
    ) -> Result:
        """Simulate the brain.

        Parameters
        ----------
        activate:
            List of ``(neurons, rate_hz)`` pairs: each group of neurons is driven
            with Poisson spiking at that rate (like optogenetic activation).
        silence:
            Neurons whose outgoing synapses are removed (like optogenetic silencing).
        duration_ms:
            Length of each trial.
        n_trials:
            Number of independent trials (simulated in parallel).
        seed:
            Random seed for the Poisson input.
        by_index:
            If True, neurons are given as model indices rather than FlyWire IDs.
        """
        p, c = self.params, self.connectome
        n, T = c.n_neurons, int(n_trials)
        rng = np.random.default_rng(seed)
        to_idx = (lambda xs: np.asarray(list(xs), np.int64)) if by_index else c.index_of

        groups = [(to_idx(ids), float(rate)) for ids, rate in activate]
        groups = [(ids, rate) for ids, rate in groups if len(ids) and rate > 0]
        stim = np.unique(np.concatenate([g[0] for g in groups])) if groups else np.zeros(0, np.int64)
        silenced = np.unique(to_idx(silence)) if silence else np.zeros(0, np.int64)

        # Scaled weight matrix, rows = presynaptic. Silenced neurons lose their outputs.
        W = c.weights.astype(np.float32) * np.float32(p.w_syn)
        if len(silenced):
            keep = np.ones(n, np.float32)
            keep[silenced] = 0
            W = sp.diags(keep).tocsr() @ W
            W.eliminate_zeros()
        W = W.tocsr()

        # Exact integration of the linear ODE over one step.
        dt = p.dt
        a = math.exp(-dt / p.tau)                       # g decay
        b = math.exp(-dt / p.t_mbr)                     # v decay
        cg = p.tau / (p.t_mbr - p.tau) * (b - a)        # contribution of g to v
        a, b, cg = np.float32(a), np.float32(b), np.float32(cg)
        theta = np.float32(p.v_th - p.v_0)              # threshold relative to rest
        u_rst = np.float32(p.v_rst - p.v_0)
        n_steps = int(round(duration_ms / dt))
        d_steps = max(1, int(round(p.t_dly / dt)))
        r_steps = int(round(p.t_rfc / dt))
        w_poi = np.float32(p.w_syn * p.f_poi)

        # State, flattened over (trial, neuron): position = trial * n + neuron.
        u = np.zeros(T * n, np.float32)    # v - v_0
        g = np.zeros(T * n, np.float32)
        tmp = np.empty_like(u)
        stim_flat = (np.arange(T)[:, None] * n + stim[None, :]).ravel()
        has_rfc = np.ones(T * n, bool)     # Poisson-driven neurons have no refractory period
        has_rfc[stim_flat] = False         # (as in the original model)

        # The dense part of each step runs in parallel threads over chunks of the state.
        n_threads = max(1, min(self.n_threads, T * n // 200_000 or 1))
        bounds = np.linspace(0, T * n, n_threads + 1).astype(np.int64)
        chunks = [slice(int(bounds[k]), int(bounds[k + 1])) for k in range(n_threads)]

        def integrate(s: slice) -> np.ndarray:
            np.multiply(g[s], cg, out=tmp[s])
            u[s] *= b
            u[s] += tmp[s]
            g[s] *= a
            return np.flatnonzero(u[s] > theta) + s.start

        pool = ThreadPoolExecutor(n_threads) if n_threads > 1 else None
        empty = np.zeros(0, np.int64)
        pending: deque = deque()                                   # spikes waiting for the synaptic delay
        refractory: deque = deque(maxlen=max(r_steps - 1, 1))      # recently spiked neurons
        use_rfc = r_steps > 1
        rec_t, rec_spk = [], []
        poisson = [(ids, rate * dt / 1000.0) for ids, rate in groups]

        try:
            for step in range(n_steps):
                # 1. integrate the membrane equations. Refractory neurons stay clamped at
                #    their reset values (v = v_rst, g = 0) and cannot spike.
                frozen = np.concatenate(refractory) if use_rfc and refractory else empty
                if pool is None:
                    spk = integrate(chunks[0])
                else:
                    spk = np.concatenate(list(pool.map(integrate, chunks)))
                if len(frozen):
                    u[frozen] = u_rst
                    g[frozen] = 0
                    if len(spk):
                        spk = spk[~np.isin(spk, frozen, assume_unique=True)]

                # 2. record spikes
                if len(spk):
                    rec_t.append(np.full(len(spk), step, np.int32))
                    rec_spk.append(spk)

                # 3. synaptic transmission of spikes emitted d_steps ago
                pending.append(spk)
                if len(pending) > d_steps:
                    old = pending.popleft()
                    if len(old):
                        tr, ne = np.divmod(old, n)
                        S = sp.csr_matrix((np.ones(len(old), np.float32), (tr, ne)), shape=(T, n))
                        X = (S @ W).tocoo()
                        g[X.row.astype(np.int64) * n + X.col] += X.data

                # Brian2 semantics for "(unless refractory)": synaptic input that
                # arrives during the refractory period is discarded.
                if len(frozen):
                    g[frozen] = 0

                # 4. Poisson drive of activated neurons
                for ids, prob in poisson:
                    hit_r, hit_c = np.nonzero(rng.random((T, len(ids))) < prob)
                    if len(hit_r):
                        u[hit_r.astype(np.int64) * n + ids[hit_c]] += w_poi

                # 5. reset; start the refractory period
                if len(spk):
                    u[spk] = u_rst
                    g[spk] = 0
                if use_rfc:
                    refractory.append(spk[has_rfc[spk]] if len(spk) else empty)
        finally:
            if pool is not None:
                pool.shutdown()

        spikes = np.concatenate(rec_spk) if rec_spk else empty
        trials, neurons_ = np.divmod(spikes, n)
        return Result(
            connectome=c,
            duration_ms=n_steps * dt,
            n_trials=T,
            times_ms=(np.concatenate(rec_t) if rec_t else np.zeros(0, np.int32)).astype(np.float64) * dt,
            trials=trials.astype(np.int32),
            neurons=neurons_.astype(np.int64),
            stimulated=stim,
            silenced=silenced,
        )
