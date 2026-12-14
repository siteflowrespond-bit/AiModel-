"""flybrain: a spiking neural network of the whole adult fruit fly brain.

Built from the FlyWire connectome (~139,000 neurons, ~15 million connections),
which is downloaded from GitHub on first use.
"""

from . import neurons
from .connectome import Connectome, download, from_files, load
from .model import FlyBrain, Params, Result

__all__ = ["Connectome", "FlyBrain", "Params", "Result", "download", "from_files", "load", "neurons"]
__version__ = "0.1.0"
