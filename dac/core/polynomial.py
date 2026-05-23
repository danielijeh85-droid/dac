"""
dac/core/polynomial.py

Polynomial utilities for the Discrete Algebraic Calculus.

Handles exact arithmetic with polynomials: evaluation, root bounds,
and conversion between representations.
"""

from fractions import Fraction
from typing import List
import math


def cauchy_bound(coefficients: List[Fraction]) -> Fraction:
    """
    Cauchy's bound for polynomial roots.
    
    All real roots of a_n x^n + ... + a_0 lie in [-R, R]
    where R = 1 + max(|a_i| / |a_n|) for i < n.
    """
    if len(coefficients) <= 1:
        return Fraction(0, 1)
    
    leading = abs(coefficients[-1])
    if leading == 0:
        return Fraction(0, 1)
    
    max_ratio = Fraction(0, 1)
    for i in range(len(coefficients) - 1):
        ratio = abs(coefficients[i]) / leading
        if ratio > max_ratio:
            max_ratio = ratio
    
    return Fraction(1, 1) + max_ratio


def evaluate_polynomial(coefficients: List[Fraction], x: Fraction) -> Fraction:
    """Evaluate polynomial at x using Horner's method."""
    result = Fraction(0, 1)
    for coeff in reversed(coefficients):
        result = result * x + coeff
    return result


def polynomial_to_string(coefficients: List[Fraction]) -> str:
    """Convert polynomial coefficients to readable string."""
    terms = []
    for i, coeff in enumerate(coefficients):
        if coeff == 0:
            continue
        if i == 0:
            terms.append(str(coeff))
        elif i == 1:
            if coeff == Fraction(1, 1):
                terms.append("x")
            elif coeff == Fraction(-1, 1):
                terms.append("-x")
            else:
                terms.append(f"{coeff}x")
        else:
            if coeff == Fraction(1, 1):
                terms.append(f"x^{i}")
            elif coeff == Fraction(-1, 1):
                terms.append(f"-x^{i}")
            else:
                terms.append(f"{coeff}x^{i}")
    
    if not terms:
        return "0"
    
    result = terms[0]
    for term in terms[1:]:
        if term[0] == '-':
            result += " - " + term[1:]
        else:
            result += " + " + term
    return result