"""Download and load the FlyWire whole-brain connectome of the adult fruit fly.

The wiring data comes from the public GitHub repository that accompanies
Shiu et al., "A Drosophila computational brain model reveals sensorimotor
processing", Nature (2024): https://github.com/philshiu/Drosophila_brain_model
(MIT licence). It is derived from the FlyWire connectome (Dorkenwald et al.,
Nature 2024; Schlegel et al., Nature 2024).

Two snapshots are available:

* ``"783"`` - FlyWire public release v783: 138,639 neurons, ~15 million connections.
* ``"630"`` - FlyWire v630, the snapshot used in the paper: 127,400 neurons.

Each connection carries a signed weight: the number of synapses from the
presynaptic neuron onto the postsynaptic neuron, multiplied by +1 for
excitatory (acetylcholine) and -1 for inhibitory (GABA, glutamate)
neurotransmitters, as predicted from electron-microscopy images.
"""

from __future__ import annotations

import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

GITHUB_REPO = "philshiu/Drosophila_brain_model"
GITHUB_REF = "main"
RAW_URL = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_REF}/{{file}}"

VERSIONS = {
    "783": {
        "neurons": "Completeness_783.csv",
        "connections": "Connectivity_783.parquet",
    },
    "630": {
        "neurons": "2023_03_23_completeness_630_final.csv",
        "connections": "2023_03_23_connectivity_630_final.parquet",
    },
}

DEFAULT_DATA_DIR = Path(os.environ.get("FLYBRAIN_DATA", Path(__file__).resolve().parent.parent / "data"))


@dataclass
class Connectome:
    """The wiring diagram of the fly brain.

    Attributes
    ----------
    flywire_ids:
        FlyWire root ID of each neuron; position ``i`` is the neuron's model index.
    weights:
        Sparse ``N x N`` CSR matrix. Row = presynaptic neuron, column =
        postsynaptic neuron, value = signed synapse count.
    version:
        Name of the connectome snapshot.
    """

    flywire_ids: np.ndarray
    weights: sp.csr_matrix
    version: str = "custom"

    def __post_init__(self) -> None:
        self.flywire_ids = np.asarray(self.flywire_ids, dtype=np.int64)
        self._index = {int(f): i for i, f in enumerate(self.flywire_ids)}

    @property
    def n_neurons(self) -> int:
        return len(self.flywire_ids)

    @property
    def n_connections(self) -> int:
        return int(self.weights.nnz)

    @property
    def n_synapses(self) -> int:
        return int(np.abs(self.weights.data).sum())

    def index_of(self, flywire_ids, missing: str = "warn") -> np.ndarray:
        """Translate FlyWire IDs into model indices.

        ``missing`` decides what happens to IDs that are not in this snapshot:
        ``"warn"`` (skip with a warning), ``"ignore"`` (skip silently) or
        ``"raise"``.
        """
        out, absent = [], []
        for f in flywire_ids:
            i = self._index.get(int(f))
            if i is None:
                absent.append(int(f))
            else:
                out.append(i)
        if absent:
            msg = f"{len(absent)} FlyWire ID(s) not in connectome v{self.version}: {absent[:5]}{'...' if len(absent) > 5 else ''}"
            if missing == "raise":
                raise KeyError(msg)
            if missing == "warn":
                print(f"warning: {msg}", file=sys.stderr)
        return np.asarray(out, dtype=np.int64)

    def __contains__(self, flywire_id) -> bool:
        return int(flywire_id) in self._index

    def summary(self) -> str:
        w = self.weights.data
        return (
            f"FlyWire connectome v{self.version}: {self.n_neurons:,} neurons, "
            f"{self.n_connections:,} connections, {self.n_synapses:,} synapses "
            f"({(w > 0).mean():.0%} of connections excitatory, {(w < 0).mean():.0%} inhibitory)"
        )

    def upstream(self, flywire_id, top: int = 10) -> pd.DataFrame:
        """Strongest inputs onto one neuron."""
        j = self.index_of([flywire_id], missing="raise")[0]
        col = self.weights.getcol(j).tocoo()
        df = pd.DataFrame({"flywire_id": self.flywire_ids[col.row], "weight": col.data})
        return df.reindex(df.weight.abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)

    def downstream(self, flywire_id, top: int = 10) -> pd.DataFrame:
        """Strongest outputs from one neuron."""
        i = self.index_of([flywire_id], missing="raise")[0]
        row = self.weights.getrow(i).tocoo()
        df = pd.DataFrame({"flywire_id": self.flywire_ids[row.col], "weight": row.data})
        return df.reindex(df.weight.abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)


def _download(file: str, dest: Path) -> None:
    url = RAW_URL.format(file=file)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    shutil.move(tmp, dest)


def download(version: str = "783", data_dir: Path | str = DEFAULT_DATA_DIR) -> dict[str, Path]:
    """Fetch the raw connectome files from GitHub (skips files already present)."""
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}; choose from {sorted(VERSIONS)}")
    data_dir = Path(data_dir)
    paths = {}
    for kind, file in VERSIONS[version].items():
        p = data_dir / file
        if not p.exists():
            _download(file, p)
        paths[kind] = p
    return paths


def from_files(neurons_csv: Path | str, connections_parquet: Path | str, version: str = "custom") -> Connectome:
    """Build a :class:`Connectome` from the CSV/parquet files of the GitHub repo."""
    ids = pd.read_csv(neurons_csv, index_col=0).index.to_numpy(dtype=np.int64)
    df = pd.read_parquet(
        connections_parquet,
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"],
    )
    n = len(ids)
    w = sp.csr_matrix(
        (
            df["Excitatory x Connectivity"].to_numpy(np.float32),
            (df["Presynaptic_Index"].to_numpy(np.int32), df["Postsynaptic_Index"].to_numpy(np.int32)),
        ),
        shape=(n, n),
    )
    w.sum_duplicates()
    w.eliminate_zeros()
    return Connectome(ids, w, version)


def load(version: str = "783", data_dir: Path | str = DEFAULT_DATA_DIR) -> Connectome:
    """Load the fly brain connectome, downloading it from GitHub on first use.

    A compact binary cache (``flybrain_v{version}.npz``) is written next to the
    raw files so later loads take about a second.
    """
    data_dir = Path(data_dir)
    cache = data_dir / f"flybrain_v{version}.npz"
    if cache.exists():
        z = np.load(cache)
        w = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        return Connectome(z["flywire_ids"], w, version)

    paths = download(version, data_dir)
    c = from_files(paths["neurons"], paths["connections"], version)
    np.savez(
        cache,
        flywire_ids=c.flywire_ids,
        data=c.weights.data,
        indices=c.weights.indices,
        indptr=c.weights.indptr,
        shape=np.array(c.weights.shape),
    )
    return c
