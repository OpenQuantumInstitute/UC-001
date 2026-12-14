"""Core algorithms package.

Provides ILP-based exact solvers for Maximum Weight Independent Set (MWIS).
"""
from core.algorithms.ilp_solver import solve_mwis_ilp

__all__ = ["solve_mwis_ilp"]
