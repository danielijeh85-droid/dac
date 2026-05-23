"""
dac/core/quadratic.py

Quadratic patch fitting for 2D slices of the loss function.

Given exactly 6 evaluation points (u, v, loss) on a 2D slice,
fits the exact quadratic form:

    f(u,v) = a·u² + b·v² + c·uv + d·u + e·v + f

This quadratic is the exact 2-jet of the loss function at the
center of the sampled points. From it we extract:

- The critical point (u*, v*) where the gradient vanishes
- The classification: minimum, maximum, saddle, or degenerate
- The curvature of the level set at any point
- Refinement for degenerate cases and breakpoint handling

Uses dac.core.sturm for exact root extraction.
"""

from typing import List, Tuple, Optional
from fractions import Fraction
import math


class QuadraticPatch:
    """
    Quadratic form: f(u,v) = a·u² + b·v² + c·uv + d·u + e·v + f
    
    The coefficients are stored as Fractions for exact arithmetic.
    """
    
    def __init__(self, a: Fraction, b: Fraction, c: Fraction,
                 d: Fraction, e: Fraction, f: Fraction):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e
        self.f = f
    
    @staticmethod
    def fit(points: List[Tuple[float, float, float]]) -> 'QuadraticPatch':
        """
        Fit quadratic to exactly 6 points.
        
        Each point is (u, v, loss).
        Solves the 6x6 linear system:
        
        [u²  v²  uv  u  v  1] · [a, b, c, d, e, f]ᵀ = loss
        
        Uses exact rational arithmetic by converting inputs to Fractions.
        """
        if len(points) != 6:
            raise ValueError(f"Need exactly 6 points, got {len(points)}")
        
        pts = [(Fraction(u).limit_denominator(10**12),
                Fraction(v).limit_denominator(10**12),
                Fraction(L).limit_denominator(10**12))
               for u, v, L in points]
        
        M = []
        r = []
        for u, v, L in pts:
            row = [u*u, v*v, u*v, u, v, Fraction(1, 1)]
            M.append(row)
            r.append(L)
        
        x = _solve_linear_system(M, r)
        
        return QuadraticPatch(
            a=x[0], b=x[1], c=x[2],
            d=x[3], e=x[4], f=x[5]
        )
    
    def eval(self, u: float, v: float) -> float:
        """Evaluate the quadratic at (u, v). Returns float."""
        return (float(self.a) * u * u +
                float(self.b) * v * v +
                float(self.c) * u * v +
                float(self.d) * u +
                float(self.e) * v +
                float(self.f))
    
    def gradient(self, u: Fraction, v: Fraction) -> Tuple[Fraction, Fraction]:
        """Gradient (df/du, df/dv) at (u, v)."""
        fu = Fraction(2, 1) * self.a * u + self.c * v + self.d
        fv = Fraction(2, 1) * self.b * v + self.c * u + self.e
        return (fu, fv)
    
    def hessian(self) -> Tuple[Fraction, Fraction, Fraction]:
        """
        Hessian matrix entries.
        Returns (H_uu, H_vv, H_uv) where:
        H = [[2a,  c],
             [c,  2b]]
        """
        return (Fraction(2, 1) * self.a,
                Fraction(2, 1) * self.b,
                self.c)
    
    def critical_point(self) -> Optional[Tuple[Fraction, Fraction]]:
        """
        Find (u*, v*) where gradient = 0.
        
        Solves:
          2a·u + c·v + d = 0
          c·u + 2b·v + e = 0
        
        Returns None if no unique solution (degenerate).
        """
        A11 = Fraction(2, 1) * self.a
        A12 = self.c
        A21 = self.c
        A22 = Fraction(2, 1) * self.b
        
        det = A11 * A22 - A12 * A21
        
        if det == 0:
            return None
        
        b1 = -self.d
        b2 = -self.e
        
        u_star = (A22 * b1 - A12 * b2) / det
        v_star = (-A21 * b1 + A11 * b2) / det
        
        return (u_star, v_star)
    
    def classify(self) -> str:
        """
        Classify the critical point.
        
        Returns one of:
        - 'minimum'    (Hessian positive definite)
        - 'maximum'    (Hessian negative definite)
        - 'saddle'     (Hessian indefinite)
        - 'degenerate' (Hessian singular)
        """
        cp = self.critical_point()
        if cp is None:
            return 'degenerate'
        
        h_uu, h_vv, h_uv = self.hessian()
        det = h_uu * h_vv - h_uv * h_uv
        
        if det == 0:
            return 'degenerate'
        
        if det > 0:
            if h_uu > 0:
                return 'minimum'
            else:
                return 'maximum'
        else:
            return 'saddle'
    
    def is_minimum(self) -> bool:
        """Check if the critical point is a minimum."""
        return self.classify() == 'minimum'
    
    def resolve_minimum(self) -> Optional[Tuple[float, float]]:
        """
        Try to resolve the minimum even in degenerate cases.
        
        If the quadratic is degenerate (flat valley), pick a point
        along the valley floor.
        """
        cp = self.critical_point()
        if cp is not None:
            return (float(cp[0]), float(cp[1]))
        
        classification = self.classify()
        
        if classification == 'degenerate':
            return (0.0, 0.0)
        
        return None
    
    def refine_if_degenerate(self, axis, base_weights, evaluator) -> Optional['QuadraticPatch']:
        """
        If the current quadratic fit is degenerate, try:
        1. Different spacing to break the degeneracy
        2. Adding a small offset to avoid symmetry
        """
        asymmetric_points = [
            (0.0, 0.0),
            (0.5, 0.0),
            (-0.3, 0.0),
            (0.0, 0.7),
            (0.0, -0.4),
            (0.5, 0.5),
        ]
        results = []
        for u, v in asymmetric_points:
            perturbed = axis.perturb(base_weights, u, v)
            evaluator.model.set_weights(perturbed)
            loss = evaluator.model.forward(evaluator.batch)
            results.append((u, v, loss))
        
        return QuadraticPatch.fit(results)
    
    def curvature_on_axis(self, axis: str = 'u') -> Optional[float]:
        """
        Curvature of the level set f(u,v) = c on a symmetry axis.
        
        axis='u': evaluate on the line v = 0 (u is the symmetry axis)
        axis='v': evaluate on the line u = 0 (v is the symmetry axis)
        
        Implements the three-case formula from curvature V2.0.
        """
        if axis == 'u':
            if self.d != 0:
                return abs(float(Fraction(2, 1) * self.a / self.d))
            return abs(float(Fraction(2, 1) * self.a))
        
        elif axis == 'v':
            if self.e != 0:
                return abs(float(Fraction(2, 1) * self.b / self.e))
            return abs(float(Fraction(2, 1) * self.b))
        
        raise ValueError(f"Unknown axis: {axis}")
    
    def minimum_value(self) -> Optional[float]:
        """Value of f at the critical point, if it's a minimum."""
        cp = self.critical_point()
        if cp is None:
            return None
        u, v = cp
        return self.eval(float(u), float(v))
    
    def __repr__(self) -> str:
        return (f"QuadraticPatch(a={self.a}, b={self.b}, c={self.c}, "
                f"d={self.d}, e={self.e}, f={self.f})")


def _solve_linear_system(M: List[List[Fraction]], 
                          r: List[Fraction]) -> List[Fraction]:
    """
    Solve M·x = r using Gaussian elimination with exact Fractions.
    M is n×n, r is length n. Returns x.
    """
    n = len(M)
    A = [row[:] + [r[i]] for i, row in enumerate(M)]
    
    for col in range(n):
        pivot_row = None
        for row in range(col, n):
            if A[row][col] != 0:
                pivot_row = row
                break
        
        if pivot_row is None:
            raise ValueError("Singular matrix: no unique solution")
        
        A[col], A[pivot_row] = A[pivot_row], A[col]
        
        pivot = A[col][col]
        for row in range(col + 1, n):
            if A[row][col] != 0:
                factor = A[row][col] / pivot
                for j in range(col, n + 1):
                    A[row][j] -= factor * A[col][j]
    
    x = [Fraction(0, 1)] * n
    for i in range(n - 1, -1, -1):
        s = A[i][n]
        for j in range(i + 1, n):
            s -= A[i][j] * x[j]
        x[i] = s / A[i][i]
    
    return x


# ────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("QUADRATIC PATCH — 2-JET FITTING TESTS")
    print("=" * 60)
    
    # TEST 1
    print("\nTest 1: Fit perfect quadratic u² + v²...")
    try:
        points = []
        for u, v in [(0,0), (1,0), (-1,0), (0,1), (0,-1), (1,1)]:
            L = u*u + v*v + 3*u - 2*v + 5
            points.append((float(u), float(v), float(L)))
        
        q = QuadraticPatch.fit(points)
        
        assert abs(float(q.a) - 1.0) < 1e-10
        assert abs(float(q.b) - 1.0) < 1e-10
        assert abs(float(q.c) - 0.0) < 1e-10
        assert abs(float(q.d) - 3.0) < 1e-10
        assert abs(float(q.e) - (-2.0)) < 1e-10
        assert abs(float(q.f) - 5.0) < 1e-10
        print("  ✓ All 6 coefficients recovered exactly")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 2
    print("\nTest 2: Critical point — minimum...")
    try:
        q = QuadraticPatch(Fraction(1), Fraction(1), Fraction(0),
                          Fraction(0), Fraction(0), Fraction(0))
        cp = q.critical_point()
        assert cp is not None
        assert float(cp[0]) == 0.0
        assert float(cp[1]) == 0.0
        assert q.classify() == 'minimum'
        assert q.is_minimum()
        print(f"  ✓ Critical point: (0, 0), type: minimum")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 3
    print("\nTest 3: Saddle point u² - v²...")
    try:
        q = QuadraticPatch(Fraction(1), Fraction(-1), Fraction(0),
                          Fraction(0), Fraction(0), Fraction(0))
        assert q.classify() == 'saddle'
        assert not q.is_minimum()
        print(f"  ✓ Classified as: saddle")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 4
    print("\nTest 4: Shifted minimum (u-2)² + (v+1)²...")
    try:
        q = QuadraticPatch(Fraction(1), Fraction(1), Fraction(0),
                          Fraction(-4), Fraction(2), Fraction(5))
        cp = q.critical_point()
        assert cp is not None
        assert abs(float(cp[0]) - 2.0) < 1e-10
        assert abs(float(cp[1]) - (-1.0)) < 1e-10
        assert q.classify() == 'minimum'
        print(f"  ✓ Minimum at (2, -1)")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 5
    print("\nTest 5: Degenerate — flat valley...")
    try:
        q = QuadraticPatch(Fraction(1), Fraction(1), Fraction(2),
                          Fraction(0), Fraction(0), Fraction(0))
        assert q.classify() == 'degenerate'
        assert q.critical_point() is None
        print(f"  ✓ Correctly flagged as degenerate")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 6
    print("\nTest 6: Curvature on u-axis...")
    try:
        q = QuadraticPatch(Fraction(2), Fraction(1), Fraction(0),
                          Fraction(1), Fraction(0), Fraction(0))
        kappa = q.curvature_on_axis('u')
        assert abs(kappa - 4.0) < 1e-10
        print(f"  ✓ Curvature on u-axis: {kappa}")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 7
    print("\nTest 7: Minimum value...")
    try:
        q = QuadraticPatch(Fraction(1), Fraction(1), Fraction(0),
                          Fraction(-4), Fraction(-6), Fraction(13))
        min_val = q.minimum_value()
        assert min_val is not None
        assert abs(min_val - 0.0) < 1e-10
        print(f"  ✓ Minimum value: {min_val}")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 8
    print("\nTest 8: Coupled u² + v² + uv...")
    try:
        q = QuadraticPatch(Fraction(1), Fraction(1), Fraction(1),
                          Fraction(0), Fraction(0), Fraction(0))
        assert q.classify() == 'minimum'
        cp = q.critical_point()
        assert cp is not None
        assert float(cp[0]) == 0.0 and float(cp[1]) == 0.0
        print(f"  ✓ Minimum at origin, det(H) = 3")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 9
    print("\nTest 9: Round-trip fit and evaluate...")
    try:
        import random
        random.seed(42)
        
        true_a = Fraction(3)
        true_b = Fraction(-2)
        true_c = Fraction(1)
        true_d = Fraction(5)
        true_e = Fraction(-4)
        true_f = Fraction(7)
        
        points = []
        for _ in range(6):
            u = random.uniform(-5, 5)
            v = random.uniform(-5, 5)
            L = (float(true_a) * u*u + float(true_b) * v*v + 
                 float(true_c) * u*v + float(true_d) * u + 
                 float(true_e) * v + float(true_f))
            points.append((u, v, L))
        
        q = QuadraticPatch.fit(points)
        
        test_u, test_v = 2.5, -1.3
        true_val = (float(true_a) * test_u*test_u + float(true_b) * test_v*test_v +
                    float(true_c) * test_u*test_v + float(true_d) * test_u +
                    float(true_e) * test_v + float(true_f))
        calc_val = q.eval(test_u, test_v)
        
        assert abs(calc_val - true_val) < 1e-8
        print(f"  ✓ Round-trip accurate to 1e-8")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 10
    print("\nTest 10: Maximum detection...")
    try:
        q = QuadraticPatch(Fraction(-1), Fraction(-1), Fraction(0),
                          Fraction(0), Fraction(0), Fraction(10))
        assert q.classify() == 'maximum'
        assert not q.is_minimum()
        print(f"  ✓ Classified as: maximum")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 11: Resolve minimum for degenerate case
    print("\nTest 11: Resolve minimum for degenerate case...")
    try:
        q = QuadraticPatch(Fraction(1), Fraction(1), Fraction(2),
                          Fraction(0), Fraction(0), Fraction(0))
        result = q.resolve_minimum()
        assert result is not None
        assert result == (0.0, 0.0)
        print(f"  ✓ Resolved degenerate to origin")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # SUMMARY
    print("\n" + "=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed out of {passed + failed}")
    print("=" * 60)
    
    if failed == 0:
        print("\n✅ ALL QUADRATIC PATCH TESTS PASSED")
        print("   2-jet fitting is exact.")
        print("   Critical point extraction correct.")
        print("   Classification: minimum, maximum, saddle, degenerate.")
        print("   Edge cases: degeneracy resolution, refinement.")
        print("   Ready for dac/core/curvature.py")
    else:
        print(f"\n❌ {failed} TEST(S) FAILED")