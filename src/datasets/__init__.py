from .urbansound8k import UrbanSound8K, US8K_CLASSES
from .sonyc import SonycUST, SONYC_COARSE_CLASSES
from .polyphonic import PolyphonicUrban
from .synthetic import SyntheticAudio

__all__ = [
    "UrbanSound8K",
    "US8K_CLASSES",
    "SonycUST",
    "SONYC_COARSE_CLASSES",
    "SyntheticAudio",
    "PolyphonicUrban",
    "build_dataset",
]


def build_dataset(name: str, **kwargs):
    name = name.lower()
    if name in {"us8k", "urbansound8k"}:
        return UrbanSound8K(**kwargs)
    if name in {"sonyc", "sonyc-ust"}:
        return SonycUST(**kwargs)
    if name in {"poly", "us8k-poly", "polyphonic"}:
        return PolyphonicUrban(**kwargs)
    if name == "synthetic":
        return SyntheticAudio(**kwargs)
    raise ValueError(f"unknown dataset '{name}'")
