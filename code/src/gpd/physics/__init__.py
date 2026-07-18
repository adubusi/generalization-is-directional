"""Deterministic reference physics solvers used for dataset generation."""

from .burgers import simulate_burgers
from .darcy import solve_darcy
from .poisson import solve_reaction_poisson
from .wave import simulate_wave

__all__ = ["simulate_burgers", "solve_darcy", "solve_reaction_poisson", "simulate_wave"]
