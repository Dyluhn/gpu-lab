"""Compatibility for existing --family-module extensions. New code can use gpu_lab.modelshape."""

from gpu_lab.modelshape import *  # noqa: F403
from gpu_lab.modelshape import __all__ as __all__
