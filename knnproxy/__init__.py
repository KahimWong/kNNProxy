"""kNNProxy: retrieval-aligned language-model detection."""

from .detectors import score_distributions
from .index import Datastore
from .model import ProxyModel

__all__ = ["Datastore", "ProxyModel", "score_distributions"]
