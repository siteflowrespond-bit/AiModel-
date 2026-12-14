"""Unit tests on tiny hand-built networks (no download needed)."""

import math

import numpy as np
import pytest
import scipy.sparse as sp

import flybrain as fb
from flybrain.model import Params


def make(edges, n):
    """Connectome from (pre, post, signed_synapses) triples; FlyWire IDs are 100 + index."""
    pre, post, w = zip(*edges) if edges else ([], [], [])
    W = sp.csr_matrix((np.asarray(w, np.float32), (pre, post)), shape=(n, n))
    return fb.Connectome(np.arange(n) + 100, W, "test")


def test_connectome_basics():
    c = make([(0, 1, 5), (1, 2, -3), (0, 2, 2)], 3)
    assert c.n_neurons == 3 and c.n_connections == 3 and c.n_synapses == 10
    assert list(c.index_of([102, 100])) == [2, 0]
    assert 101 in c and 999 not in c
    with pytest.raises(KeyError):
        c.index_of([999], missing="raise")
    assert len(c.index_of([999, 100], missing="ignore")) == 1
    assert c.upstream(102).weight.tolist() == [-3, 2]
    assert c.downstream(100).flywire_id.tolist() == [101, 102]


def test_silent_without_input():
    res = fb.FlyBrain(make([(0, 1, 50)], 2)).run(duration_ms=200, n_trials=3, seed=0)
    assert res.n_spikes == 0


def test_poisson_drive_rate():
    c = make([], 5)
    res = fb.FlyBrain(c).run(activate=[([100, 101, 102, 103, 104], 100)], duration_ms=2000, n_trials=20, seed=1)
    rates = res.rates()
    assert rates.stimulated.all()
    # each Poisson event causes exactly one spike (minus rare same-step coincidences)
    assert 90 < rates.rate_hz.mean() < 105


def test_single_spike_threshold_matches_analytic_psp():
    """A lone input spike fires the target only if the analytic PSP peak exceeds threshold.

    PSP(t) = w * w_syn * tau / (t_mbr - tau) * (exp(-t/t_mbr) - exp(-t/tau)).
    With the default constants the critical weight is ~161.5 synapses.
    """
    p = Params()
    tm, tau = p.t_mbr, p.tau
    t_peak = math.log(tm / tau) * tm * tau / (tm - tau)
    kernel_peak = p.w_syn * tau / (tm - tau) * (math.exp(-t_peak / tm) - math.exp(-t_peak / tau))
    w_crit = (p.v_th - p.v_0) / kernel_peak
    assert 150 < w_crit < 170

    def relay_ratio(w):
        c = make([(0, 1, w)], 2)
        # sparse input (1 Hz) so consecutive PSPs practically never overlap
        res = fb.FlyBrain(c, p).run(activate=[([100], 1)], duration_ms=4000, n_trials=20, seed=11)
        return (res.neurons == 1).sum() / max((res.neurons == 0).sum(), 1)

    assert relay_ratio(math.floor(w_crit * 0.97)) < 0.1
    assert relay_ratio(math.ceil(w_crit * 1.03)) > 0.9


def test_strong_synapse_relays_spikes_with_delay():
    p = Params()
    c = make([(0, 1, 400)], 2)  # one spike of neuron 0 is enough to fire neuron 1
    res = fb.FlyBrain(c, p).run(activate=[([100], 20)], duration_ms=2000, n_trials=5, seed=2)
    t0 = res.times_ms[res.neurons == 0]
    t1 = res.times_ms[res.neurons == 1]
    assert len(t1) == pytest.approx(len(t0), rel=0.1)
    # first relayed spike comes after the synaptic delay plus integration time
    first_in, first_out = t0[res.trials[res.neurons == 0] == 0].min(), t1[res.trials[res.neurons == 1] == 0].min()
    assert p.t_dly < first_out - first_in < p.t_dly + 3


def test_refractory_period_limits_rate():
    p = Params()
    # neuron 1 is bombarded by 20 drivers at high rate; it cannot fire faster than 1 / t_rfc
    edges = [(i, 20, 400) for i in range(20)]
    c = make(edges, 21)
    res = fb.FlyBrain(c, p).run(activate=[(list(range(100, 120)), 500)], duration_ms=500, n_trials=2, seed=3)
    t = np.sort(res.times_ms[(res.neurons == 20) & (res.trials == 0)])
    assert len(t) > 10
    assert np.diff(t).min() >= p.t_rfc - 1e-9


def test_inhibition_and_silencing():
    # 0 excites 2; 1 inhibits 2
    c = make([(0, 2, 400), (1, 2, -2000)], 3)
    brain = fb.FlyBrain(c)
    kw = dict(duration_ms=1000, n_trials=5, seed=4)
    base = brain.run(activate=[([100], 50)], **kw).rate_of(102)
    inhibited = brain.run(activate=[([100], 50), ([101], 200)], **kw).rate_of(102)
    rescued = brain.run(activate=[([100], 50), ([101], 200)], silence=[101], **kw).rate_of(102)
    assert base > 30
    assert inhibited < 0.5 * base
    assert rescued == pytest.approx(base, rel=0.15)


def test_trials_are_independent_and_seeded():
    c = make([(0, 1, 300)], 2)
    a = fb.FlyBrain(c).run(activate=[([100], 50)], duration_ms=300, n_trials=4, seed=7)
    b = fb.FlyBrain(c).run(activate=[([100], 50)], duration_ms=300, n_trials=4, seed=7)
    assert np.array_equal(a.times_ms, b.times_ms)
    per_trial = [np.sort(a.times_ms[(a.trials == k) & (a.neurons == 0)]) for k in range(4)]
    assert not all(np.array_equal(per_trial[0], x) for x in per_trial[1:])


def test_threaded_matches_single_thread():
    rng = np.random.default_rng(0)
    n = 3000
    edges = list(zip(rng.integers(0, n, 30000), rng.integers(0, n, 30000), rng.integers(-5, 30, 30000)))
    c = make(edges, n)
    kw = dict(activate=[(list(range(100, 160)), 150)], duration_ms=100, n_trials=80, seed=5)
    a = fb.FlyBrain(c, n_threads=1).run(**kw)
    b = fb.FlyBrain(c, n_threads=4).run(**kw)
    assert a.n_spikes == b.n_spikes > 0
    assert np.array_equal(np.sort(a.neurons), np.sort(b.neurons))
