"""Implemented functionalities to fit and sample density functions."""

from velocefw.prior.implemented_density.gaussian_kde import KDEDensity, KDESlice
from velocefw.prior.implemented_density.spline import SplineDensity
from velocefw.prior.implemented_density.uniform import UniformDensity, UniformDensity1D

__all__ = [
    "KDEDensity",
    "KDESlice",
    "SplineDensity",
    "UniformDensity",
    "UniformDensity1D",
]
