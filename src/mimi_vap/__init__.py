"""Deprecated alias: this package was renamed to vap2 (VAP-2). Import from vap2 instead."""

import warnings

from vap2 import Predictor, Stream, __version__, predict_file

warnings.warn("mimi_vap was renamed to vap2; import from vap2 instead", DeprecationWarning, stacklevel=2)

__all__ = ["Predictor", "Stream", "predict_file"]
