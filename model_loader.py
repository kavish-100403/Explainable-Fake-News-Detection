"""Load the saved models and tokenizer, which were created with Keras 2.

Keras 3 (TensorFlow 2.16+) rejects a few leftover settings in the .h5 files and has
moved the Tokenizer class that tokenizer.pickle refers to. Both are handled here
so the original files keep working without retraining.
"""

import pickle

from tensorflow.keras.layers import LSTM, SpatialDropout1D
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import register_keras_serializable


@register_keras_serializable(package="fake_news")
class _SpatialDropout1D(SpatialDropout1D):
    def __init__(self, *args, trainable=True, noise_shape=None, **kwargs):
        super().__init__(*args, **kwargs)


@register_keras_serializable(package="fake_news")
class _LSTM(LSTM):
    def __init__(self, *args, time_major=False, **kwargs):
        super().__init__(*args, **kwargs)


class _TokenizerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Tokenizer" and module.startswith("keras"):
            return Tokenizer
        return super().find_class(module, name)


def load_saved_model(path):
    """Load a trained model for prediction only."""
    custom_objects = {"SpatialDropout1D": _SpatialDropout1D, "LSTM": _LSTM}
    return load_model(path, custom_objects=custom_objects, compile=False)


def load_tokenizer(path):
    with open(path, "rb") as handle:
        return _TokenizerUnpickler(handle).load()
