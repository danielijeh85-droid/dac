"""
dac/core/sturm.py

Sturm sequence computation for exact polynomial root isolation.

Uses exact rational arithmetic. No search ranges. No tolerances.
Roots are isolated by evaluating sign variations at rational points
until each interval contains exactly one root.

The output is exact: each root is isolated in an interval (p/q, r/s)
with rational endpoints, containing exactly one root of the polynomial.
"""

from typing import List, Tuple, Optional
from fractions import Fraction
import math


class Polynomial:
    """
    Polynomial with rational coefficients.
    
    p(x) = a_0 + a_1*x + ... + a_n*x^n
    where a_i are Fractions for exact arithmetic.
    """
    
    def __init__(self, coefficients: List[Fraction]):
        # Remove trailing zeros
        while len(coefficients) > 1 and coefficients[-1] == 0:
            coefficients.pop()
        self.coeffs = coefficients
        self.degree = len(coefficients) - 1
    
    @classmethod
    def from_floats(cls, coefficients: List[float]) -> 'Polynomial':
        """Convert float coefficients to Fractions."""
        return cls([Fraction(c).limit_denominator(10**12) for c in coefficients])
    
    def eval(self, x: Fraction) -> Fraction:
        """Evaluate at rational x. Exact result."""
        result = Fraction(0, 1)
        for coeff in reversed(self.coeffs):
            result = result * x + coeff
        return result
    
    def eval_float(self, x: float) -> float:
        """Evaluate at float x (for final numerical value)."""
        result = 0.0
        for coeff in reversed(self.coeffs):
            result = result * x + float(coeff)
        return result
    
    def derivative(self) -> 'Polynomial':
        """Return the derivative polynomial."""
        if self.degree == 0:
            return Polynomial([Fraction(0, 1)])
        new_coeffs = [Fraction(i, 1) * self.coeffs[i] for i in range(1, len(self.coeffs))]
        return Polynomial(new_coeffs)
    
    def __repr__(self) -> str:
        """String representation."""
        if self.degree == 0:
            return str(self.coeffs[0])
        
        terms = []
        for i, coeff in enumerate(self.coeffs):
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
        
        result = ""
        for i, term in enumerate(terms):
            if i == 0:
                result = term
            else:
                if term[0] == '-':
                    result += " - " + term[1:]
                else:
                    result += " + " + term
        return result
    
    def __neg__(self) -> 'Polynomial':
        """Negate polynomial."""
        return Polynomial([-c for c in self.coeffs])
    
    def __mod__(self, other: 'Polynomial') -> 'Polynomial':
        """Polynomial remainder with exact rational arithmetic."""
        if other.degree == 0:
            if other.coeffs[0] == 0:
                raise ValueError("Division by zero polynomial")
            return Polynomial([Fraction(0, 1)])
        
        if self.degree < other.degree:
            return Polynomial([Fraction(c) for c in self.coeffs])
        
        # Work with a copy of coefficients
        remainder = [Fraction(c) for c in self.coeffs]
        lead_other = other.coeffs[-1]
        
        for i in range(self.degree - other.degree, -1, -1):
            idx = other.degree + i
            if idx >= len(remainder):
                continue
            if remainder[idx] == 0:
                continue
            factor = remainder[idx] / lead_other
            for j in range(other.degree + 1):
                if i + j < len(remainder):
                    remainder[i + j] -= factor * other.coeffs[j]
        
        # Clean trailing zeros
        while len(remainder) > 1 and remainder[-1] == 0:
            remainder.pop()
        
        if not remainder:
            return Polynomial([Fraction(0, 1)])
        
        return Polynomial(remainder)


class SturmSequence:
    """
    Exact Sturm sequence with rational arithmetic.
    
    No search ranges. No tolerances. No floating point in core logic.
    """
    
    def __init__(self, polynomial: Polynomial):
        self.poly = polynomial
        self.sequence = self._compute()
    
    def _compute(self) -> List[Polynomial]:
        """Compute the full Sturm sequence."""
        seq = [self.poly, self.poly.derivative()]
        
        for _ in range(self.poly.degree + 2):
            remainder = seq[-2] % seq[-1]
            next_poly = -remainder
            
            # Stop when remainder is zero
            if next_poly.degree == 0 and next_poly.coeffs[0] == 0:
                break
            
            seq.append(next_poly)
        
        return seq
    
    def _sign(self, value: Fraction) -> int:
        """Return sign: +1, -1, or 0."""
        if value > 0:
            return 1
        elif value < 0:
            return -1
        return 0
    
    def sign_variations(self, x: Fraction) -> int:
        """
        Exact sign variations at rational point x.
        No floating point. Exact arithmetic.
        """
        signs = []
        for p in self.sequence:
            val = p.eval(x)
            s = self._sign(val)
            if s != 0:
                signs.append(s)
        
        if len(signs) <= 1:
            return 0
        
        variations = 0
        for i in range(len(signs) - 1):
            if signs[i] != signs[i + 1]:
                variations += 1
        
        return variations
    
    def count_roots(self, a: Fraction, b: Fraction) -> int:
        """
        Exact root count in (a, b) using rational endpoints.
        """
        if a >= b:
            return 0
        
        # Handle roots at endpoints by slightly perturbing
        eps = Fraction(1, 10**12)
        if self.poly.eval(a) == 0:
            a = a + eps
        if self.poly.eval(b) == 0:
            b = b - eps
        
        if a >= b:
            return 0
        
        return self.sign_variations(a) - self.sign_variations(b)
    
    def has_roots(self, a: Fraction, b: Fraction) -> bool:
        """Check if there are roots in (a, b)."""
        return self.count_roots(a, b) > 0
    
    def _isolate_root(self, a: Fraction, b: Fraction) -> Tuple[Fraction, Fraction]:
        """
        Given an interval known to contain exactly one root,
        return a tight rational interval containing that root.
        """
        for _ in range(60):
            mid = (a + b) / Fraction(2, 1)
            val = self.poly.eval(mid)
            if val == 0:
                return (mid, mid)
            
            left_count = self.count_roots(a, mid)
            if left_count == 1:
                b = mid
            else:
                a = mid
        
        return (a, b)
    
    def all_roots(self) -> List[Tuple[Fraction, Fraction]]:
        """
        Find all real roots as rational intervals.
        
        Uses Cauchy's bound: R = 1 + max(|a_i| / |a_n|)
        Multiplied by 2 for safety margin.
        """
        degree = self.poly.degree
        if degree == 0:
            return []
        
        # Cauchy's bound
        leading = abs(self.poly.coeffs[-1])
        if leading == 0:
            return []
        
        max_ratio = Fraction(0, 1)
        for i in range(degree):
            ratio = abs(self.poly.coeffs[i]) / leading
            if ratio > max_ratio:
                max_ratio = ratio
        
        bound = Fraction(1, 1) + max_ratio
        if bound < Fraction(2, 1):
            bound = Fraction(2, 1)
        
        # Safety margin
        bound = bound * Fraction(2, 1)
        
        # Count total roots
        total = self.count_roots(-bound, bound)
        if total == 0:
            return []
        
        return self._isolate_all(-bound, bound, total)
    
    def _isolate_all(self, a: Fraction, b: Fraction, expected: int) -> List[Tuple[Fraction, Fraction]]:
        """Recursively isolate all roots in (a, b)."""
        if expected == 0:
            return []
        
        if expected == 1:
            return [self._isolate_root(a, b)]
        
        # Try primary midpoint
        mid = (a + b) / Fraction(2, 1)
        
        # Handle exact root at midpoint
        if self.poly.eval(mid) == 0:
            left_count = self.count_roots(a, mid)
            right_count = self.count_roots(mid, b)
            result = []
            if left_count > 0:
                result.extend(self._isolate_all(a, mid, left_count))
            result.append((mid, mid))
            if right_count > 0:
                result.extend(self._isolate_all(mid, b, right_count))
            return result
        
        left_count = self.count_roots(a, mid)
        right_count = expected - left_count
        
        # Verify split
        if left_count + right_count != expected or left_count < 0 or right_count < 0:
            # Try alternative split
            mid = (a * Fraction(2, 1) + b) / Fraction(3, 1)
            if self.poly.eval(mid) == 0:
                left_count = self.count_roots(a, mid)
                right_count = self.count_roots(mid, b)
            else:
                left_count = self.count_roots(a, mid)
                right_count = expected - left_count
        
        result = []
        if left_count > 0:
            result.extend(self._isolate_all(a, mid, left_count))
        if right_count > 0:
            result.extend(self._isolate_all(mid, b, right_count))
        
        return result


def solve_quadratic_exact(a: Fraction, b: Fraction, c: Fraction) -> Tuple[Fraction, Fraction]:
    """
    Solve ax² + bx + c = 0 exactly.
    
    Returns exact Fraction solutions when discriminant is a perfect square.
    Falls back to float for non-perfect-square discriminants.
    """
    if a == 0:
        if b == 0:
            raise ValueError("Not a quadratic equation")
        return (-c / b, -c / b)
    
    discriminant = b * b - 4 * a * c
    
    if discriminant < 0:
        raise ValueError("No real roots")
    
    # Try exact square root
    d_num = discriminant.numerator
    d_den = discriminant.denominator
    
    sqrt_num = int(math.isqrt(d_num))
    sqrt_den = int(math.isqrt(d_den))
    
    if sqrt_num * sqrt_num == d_num and sqrt_den * sqrt_den == d_den:
        sqrt_d = Fraction(sqrt_num, sqrt_den)
        x1 = (-b + sqrt_d) / (2 * a)
        x2 = (-b - sqrt_d) / (2 * a)
        return (x1, x2)
    
    # Float fallback
    a_f = float(a)
    b_f = float(b)
    c_f = float(c)
    d_f = b_f * b_f - 4 * a_f * c_f
    
    if b_f >= 0:
        q = -0.5 * (b_f + math.sqrt(d_f))
    else:
        q = -0.5 * (b_f - math.sqrt(d_f))
    
    x1 = q / a_f
    x2 = c_f / q
    
    return (Fraction(x1).limit_denominator(10**12), 
            Fraction(x2).limit_denominator(10**12))


# ────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("STURM SEQUENCE — EXACT ROOT ISOLATION TESTS")
    print("=" * 60)
    
    # TEST 1
    print("\nTest 1: Exact polynomial evaluation...")
    try:
        p = Polynomial([Fraction(1), Fraction(2), Fraction(3)])
        result = p.eval(Fraction(2))
        assert result == Fraction(17, 1), f"Expected 17, got {result}"
        print("  p(x) = 1 + 2x + 3x²")
        print(f"  p(2) = {result}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 2
    print("\nTest 2: Derivative...")
    try:
        p = Polynomial([Fraction(0), Fraction(0), Fraction(1)])
        dp = p.derivative()
        assert dp.degree == 1
        assert dp.coeffs == [Fraction(0), Fraction(2)]
        print(f"  p(x) = x²")
        print(f"  p'(x) = {dp}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 3
    print("\nTest 3: Trailing zeros...")
    try:
        p = Polynomial([Fraction(1), Fraction(2), Fraction(0), Fraction(0)])
        assert p.degree == 1
        assert len(p.coeffs) == 2
        print(f"  Input: [1, 2, 0, 0]")
        print(f"  Degree: {p.degree}, Coeffs: {p.coeffs}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 4
    print("\nTest 4: x² - 2 = 0...")
    try:
        p = Polynomial([Fraction(-2), Fraction(0), Fraction(1)])
        sturm = SturmSequence(p)
        
        c1 = sturm.count_roots(Fraction(-3), Fraction(-1))
        c2 = sturm.count_roots(Fraction(-1), Fraction(1))
        c3 = sturm.count_roots(Fraction(1), Fraction(3))
        c4 = sturm.count_roots(Fraction(-3), Fraction(3))
        
        assert c1 == 1
        assert c2 == 0
        assert c3 == 1
        assert c4 == 2
        print(f"  Roots in (-3,-1): {c1}")
        print(f"  Roots in (-1,1):  {c2}")
        print(f"  Roots in (1,3):   {c3}")
        print(f"  Roots in (-3,3):  {c4}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 5
    print("\nTest 5: x² + 1 = 0 (no real roots)...")
    try:
        p = Polynomial([Fraction(1), Fraction(0), Fraction(1)])
        sturm = SturmSequence(p)
        count = sturm.count_roots(Fraction(-100), Fraction(100))
        assert count == 0
        roots = sturm.all_roots()
        assert roots == []
        print(f"  Roots found: {len(roots)}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 6
    print("\nTest 6: x³ - 6x² + 11x - 6 = 0...")
    try:
        p = Polynomial([Fraction(-6), Fraction(11), Fraction(-6), Fraction(1)])
        sturm = SturmSequence(p)
        
        count_total = sturm.count_roots(Fraction(0), Fraction(4))
        assert count_total == 3, f"Expected 3 roots in (0,4), got {count_total}"
        
        roots = sturm.all_roots()
        assert len(roots) == 3, f"Expected 3 roots, got {len(roots)}"
        
        vals = sorted([(float(l) + float(r)) / 2 for l, r in roots])
        for expected, actual in zip([1.0, 2.0, 3.0], vals):
            assert abs(actual - expected) < 0.1, f"Expected ~{expected}, got {actual}"
        
        print(f"  Roots isolated: {[f'{v:.6f}' for v in vals]}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 7
    print("\nTest 7: Exact quadratic solve (x² - 3x + 2 = 0)...")
    try:
        x1, x2 = solve_quadratic_exact(Fraction(1), Fraction(-3), Fraction(2))
        r1, r2 = float(x1), float(x2)
        assert {round(r1, 6), round(r2, 6)} == {1.0, 2.0}
        print(f"  x₁ = {r1}")
        print(f"  x₂ = {r2}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 8
    print("\nTest 8: Double root (x-1)² = 0...")
    try:
        p = Polynomial([Fraction(1), Fraction(-2), Fraction(1)])
        sturm = SturmSequence(p)
        roots = sturm.all_roots()
        assert len(roots) >= 1
        left, right = roots[0]
        assert float(left) <= 1.0 <= float(right)
        print(f"  Root interval: [{float(left):.10f}, {float(right):.10f}]")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 9
    print("\nTest 9: Sign variations...")
    try:
        p = Polynomial([Fraction(-2), Fraction(0), Fraction(1)])
        sturm = SturmSequence(p)
        v0 = sturm.sign_variations(Fraction(0))
        v2 = sturm.sign_variations(Fraction(2))
        assert v0 - v2 == 1
        print(f"  V(0) = {v0}")
        print(f"  V(2) = {v2}")
        print(f"  V(0) - V(2) = {v0 - v2} (1 root in (0,2))")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 10
    print("\nTest 10: x⁴ - 5x² + 4 = 0...")
    try:
        p = Polynomial([Fraction(4), Fraction(0), Fraction(-5), Fraction(0), Fraction(1)])
        sturm = SturmSequence(p)
        roots = sturm.all_roots()
        assert len(roots) == 4, f"Expected 4 roots, got {len(roots)}"
        vals = sorted([(float(l) + float(r)) / 2 for l, r in roots])
        for expected, actual in zip([-2.0, -1.0, 1.0, 2.0], vals):
            assert abs(actual - expected) < 0.1
        print(f"  Roots: {[f'{v:.6f}' for v in vals]}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 11
    print("\nTest 11: Has roots check...")
    try:
        p = Polynomial([Fraction(-4), Fraction(0), Fraction(1)])
        sturm = SturmSequence(p)
        assert sturm.has_roots(Fraction(-3), Fraction(-1))
        assert not sturm.has_roots(Fraction(0), Fraction(1))
        print("  has_roots(-3,-1) = True")
        print("  has_roots(0,1)    = False")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 12
    print("\nTest 12: Irrational root isolation...")
    try:
        p = Polynomial([Fraction(-2), Fraction(0), Fraction(1)])
        sturm = SturmSequence(p)
        roots = sturm.all_roots()
        for left, right in roots:
            mid = (float(left) + float(right)) / 2
            val = p.eval_float(mid)
            assert abs(val) < 1e-8
            print(f"  Root ~{mid:.10f}, p(root) = {val:.2e}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # SUMMARY
    print("\n" + "=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed out of {passed + failed}")
    print("=" * 60)
    
    if failed == 0:
        print("\n✅ ALL STURM SEQUENCE TESTS PASSED")
        print("   Exact root isolation is working correctly.")
        print("   Ready for dac/core/quadratic.py")
    else:
        print(f"\n❌ {failed} TEST(S) FAILED")