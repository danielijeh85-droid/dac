"""
dac/core — Mathematical engine of the Discrete Algebraic Calculus.

Modules:
  sturm.py      — Exact polynomial root isolation
  quadratic.py  — 2-jet fitting on 2D slices
  curvature.py  — Level set curvature formulas
  polynomial.py — Polynomial utilities
  exactness.py  — Exactness hierarchy
"""

from sturm import Polynomial, SturmSequence, solve_quadratic_exact
from quadratic import QuadraticPatch
from curvature import (
    compute_curvature,
    curvature_from_quadratic,
    detect_extremum,
    CurvatureCase,
)
from exactness import (
    ExactnessLevel,
    separation_principle,
    required_points,
)

__all__ = [
    'Polynomial',
    'SturmSequence',
    'solve_quadratic_exact',
    'QuadraticPatch',
    'compute_curvature',
    'curvature_from_quadratic',
    'detect_extremum',
    'CurvatureCase',
    'ExactnessLevel',
    'separation_principle',
    'required_points',
]