"""
dac/core/exactness.py

Exactness hierarchy from V2.0 specification.

Level 0: Exact match — algebraic model equals true function
Level 1: 2-jet determines curvature exactly
Level 2: (d+1)(d+2)/2 points for degree-d interpolation
Level 3: O(h²) asymptotic error for quadratic fit with spacing h

The Separation Principle:
  "The calculus itself never approximates. It is an exact map
   from an algebraic model to curvature values. The *modeling*
   step is where approximation occurs."
"""

from enum import Enum


class ExactnessLevel(Enum):
    LEVEL_0 = 0  # Exact match (Theorem 3.1)
    LEVEL_1 = 1  # 2-jet determines curvature
    LEVEL_2 = 2  # Interpolation exact for algebraic curves
    LEVEL_3 = 3  # O(h²) asymptotic from smooth curves


def required_points(degree: int) -> int:
    """
    Number of points required for unique degree-d interpolation
    of a curve in 2D.
    
    Formula: (d+1)(d+2)/2
    For quadratic (d=2): 6 points
    """
    return (degree + 1) * (degree + 2) // 2


def exactness_level_from_fit(true_function_is_algebraic: bool,
                              uses_2jet: bool,
                              interpolation_degree: int,
                              sample_spacing: float = 0.0) -> ExactnessLevel:
    """Determine the exactness level of a computation."""
    if true_function_is_algebraic and not uses_2jet:
        return ExactnessLevel.LEVEL_0
    if uses_2jet:
        return ExactnessLevel.LEVEL_1
    if interpolation_degree >= 0:
        return ExactnessLevel.LEVEL_2
    return ExactnessLevel.LEVEL_3


def separation_principle() -> str:
    """Return the Separation Principle statement."""
    return (
        "The calculus itself never approximates. "
        "It is an exact map from an algebraic model to curvature values. "
        "The *modeling* step is where approximation occurs."
    )


def comparison_table() -> str:
    """Return comparison table: Classical vs Discrete Algebraic."""
    return """
    | Classical Calculus          | Discrete Algebraic Calculus    |
    |-----------------------------|-------------------------------|
    | Smooth kernel selection     | Fit algebraic patch (degree d)|
    | Differentiate (choose step) | Extract roots (solve φ(v)=c)  |
    | Approximate derivatives     | Exact derivatives of patch    |
    | Limit-taking                | Root-extraction               |
    """