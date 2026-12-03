"""Build Part 1 classifiers with a shared prediction interface."""

from collections.abc import Mapping
from functools import partial

from common import SEED

from .ensemble import Classifier, SoftVotingEnsemble
from .sklearn_models import GaussianNBClassifier, RBFSVMClassifier
from .softmax import SoftmaxRegression


_MODEL_CONSTRUCTORS = {
    "softmax": SoftmaxRegression,
    "rbf_svm": RBFSVMClassifier,
    "gaussian_nb": GaussianNBClassifier,
}
MODEL_NAMES = tuple(_MODEL_CONSTRUCTORS)

__all__ = [
    "MODEL_NAMES",
    "GaussianNBClassifier",
    "RBFSVMClassifier",
    "SoftVotingEnsemble",
    "SoftmaxRegression",
    "make_ensemble",
    "make_model",
]


def make_model(
    name: str, params: Mapping[str, object] | None = None, *, seed: int = SEED
) -> Classifier:
    """Create a fresh classifier, optionally overriding constructor defaults."""
    if name not in _MODEL_CONSTRUCTORS:
        raise ValueError(f"Unknown classifier {name!r}. Choose from {MODEL_NAMES}")
    options = dict(params) if params is not None else {}
    if name == "rbf_svm":
        options.setdefault("seed", seed)
    return _MODEL_CONSTRUCTORS[name](**options)


def make_ensemble(
    model_settings: Mapping[str, Mapping[str, object]] | None = None, *, seed: int = SEED
) -> SoftVotingEnsemble:
    """Create the three-model ensemble with optional per-model overrides."""
    settings = model_settings if model_settings is not None else {}
    unknown_names = set(settings).difference(MODEL_NAMES)
    if unknown_names:
        raise ValueError(f"Unknown ensemble classifiers: {', '.join(sorted(unknown_names))}")
    factories = {
        name: partial(make_model, name, dict(settings.get(name, {})), seed=seed)
        for name in MODEL_NAMES
    }
    return SoftVotingEnsemble(factories)
