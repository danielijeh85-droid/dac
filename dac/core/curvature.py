"""
dac/core/curvature.py

Curvature computation for level sets f(u,v) = c.

Implements the three-case structure from V2.0:
  Case A: f_v ≠ 0 → κ = |f_uu / f_v|
  Case B: f_v = 0, f_u = 0 by symmetry → full implicit formula
  Case C: Degenerate → flag for higher-order analysis

The curvature of a level set at a point measures how sharply
the loss function bends. At the global minimum, the level set
contracts to a point — infinite curvature.
"""

from typing import Optional, Tuple
from fractions import Fraction
from enum import Enum
import math


class CurvatureCase(Enum):
    CASE_A = "A"          # f_v ≠ 0, simple formula
    CASE_B_FINITE = "B1"  # f_v = 0, f_u = 0, finite via full formula
    CASE_B_SINGULAR = "B2" # f_v = 0, f_u = 0, singular (infinite curvature)
    CASE_B_HIGHER = "B3"  # f_v = 0, f_u = 0, need higher-order
    DEGENERATE = "D"      # Cannot determine


def compute_curvature(f_u: float, f_v: float, 
                       f_uu: float, f_uv: float, f_vv: float,
                       eps: float = 1e-12) -> Tuple[float, CurvatureCase, str]:
    """
    Compute curvature of level set f(u,v) = c.
    
    Args:
        f_u, f_v: First partial derivatives
        f_uu, f_uv, f_vv: Second partial derivatives
        eps: Threshold for zero detection
    
    Returns:
        (kappa, case, message)
    """
    
    # Case A: f_v ≠ 0 — implicit function theorem applies
    if abs(f_v) > eps:
        kappa = abs(f_uu / f_v)
        return (kappa, CurvatureCase.CASE_A, f"Case A: κ = |f_uu/f_v| = {kappa:.6f}")
    
    # f_v ≈ 0: need full formula or degenerate analysis
    
    # Compute full implicit formula numerator and denominator
    num = abs(f_v**2 * f_uu - 2*f_u*f_v*f_uv + f_u**2 * f_vv)
    den = (f_u**2 + f_v**2)**(3/2)
    
    if den > eps:
        kappa = num / den
        case = CurvatureCase.CASE_B_FINITE
        return (kappa, case, f"Case B1: Full formula, κ = {kappa:.6f}")
    
    # Both f_u ≈ 0 and f_v ≈ 0: level set is singular
    if abs(f_uu) > eps or abs(f_vv) > eps or abs(f_uv) > eps:
        return (float('inf'), CurvatureCase.CASE_B_SINGULAR, 
                "Case B2: Singular — infinite curvature (possible extremum)")
    
    # Everything near zero: higher-order analysis needed
    return (0.0, CurvatureCase.CASE_B_HIGHER,
            "Case B3: Higher-order analysis required")


def curvature_from_quadratic(a: Fraction, b: Fraction, c: Fraction,
                              d: Fraction, e: Fraction,
                              at_u: float = 0.0, at_v: float = 0.0) -> dict:
    """
    Compute curvature from quadratic coefficients at a point.
    
    f(u,v) = a·u² + b·v² + c·uv + d·u + e·v + f
    
    At point (u,v):
      f_u = 2a·u + c·v + d
      f_v = 2b·v + c·u + e
      f_uu = 2a
      f_uv = c
      f_vv = 2b
    """
    u = at_u
    v = at_v
    
    f_u = 2*float(a)*u + float(c)*v + float(d)
    f_v = 2*float(b)*v + float(c)*u + float(e)
    f_uu = 2*float(a)
    f_uv = float(c)
    f_vv = 2*float(b)
    
    kappa, case, msg = compute_curvature(f_u, f_v, f_uu, f_uv, f_vv)
    
    return {
        'kappa': kappa,
        'case': case.value,
        'message': msg,
        'f_u': f_u,
        'f_v': f_v,
        'f_uu': f_uu,
        'f_uv': f_uv,
        'f_vv': f_vv
    }


def detect_extremum(kappa: float, case: CurvatureCase) -> str:
    """
    Interpret curvature for optimization.
    
    - Infinite curvature (Case B2): level set has contracted to a point → extremum
    - Zero curvature (Case B3): flat region → degenerate, move elsewhere
    - Finite curvature: normal point on the level set
    """
    if case == CurvatureCase.CASE_B_SINGULAR:
        return "EXTREMUM (level set contracted to point)"
    elif case == CurvatureCase.CASE_B_HIGHER:
        return "FLAT (degenerate region, no gradient information)"
    elif case == CurvatureCase.DEGENERATE:
        return "UNKNOWN (cannot determine)"
    else:
        return f"REGULAR (κ = {kappa:.6f})"


# ────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("CURVATURE — LEVEL SET CURVATURE TESTS")
    print("=" * 60)
    
    # TEST 1: Case A — simple formula
    print("\nTest 1: Case A (f_v ≠ 0)...")
    try:
        # Circle: f(u,v) = u² + v², at (0, 1): f_u=0, f_v=2, f_uu=2
        # κ = |2/2| = 1
        kappa, case, msg = compute_curvature(0, 2, 2, 0, 0)
        assert case == CurvatureCase.CASE_A
        assert abs(kappa - 1.0) < 1e-10
        print(f"  {msg}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 2: Case A — different point on circle
    print("\nTest 2: Circle at (1, 0)...")
    try:
        # f_u = 2, f_v = 0 → need to use u as parameter
        # But our formula uses f_v. This is Case B territory.
        kappa, case, msg = compute_curvature(2, 0, 2, 0, 2)
        # Full formula: num = |0²·2 - 2·2·0·0 + 2²·2| = 8
        # den = (4+0)^(3/2) = 8
        # κ = 8/8 = 1
        assert abs(kappa - 1.0) < 1e-10
        print(f"  {msg}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 3: Case B2 — singular (global minimum)
    print("\nTest 3: Case B2 — singular point...")
    try:
        # f(u,v) = u² + v² at (0,0): f_u=0, f_v=0, f_uu=2
        kappa, case, msg = compute_curvature(0, 0, 2, 0, 2)
        assert case == CurvatureCase.CASE_B_SINGULAR
        assert kappa == float('inf')
        interpretation = detect_extremum(kappa, case)
        print(f"  {msg}")
        print(f"  Interpretation: {interpretation}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 4: Case B3 — flat region
    print("\nTest 4: Case B3 — flat region...")
    try:
        kappa, case, msg = compute_curvature(0, 0, 0, 0, 0)
        assert case == CurvatureCase.CASE_B_HIGHER
        interpretation = detect_extremum(kappa, case)
        print(f"  {msg}")
        print(f"  Interpretation: {interpretation}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 5: Curvature from quadratic
    print("\nTest 5: Curvature from quadratic patch...")
    try:
        from quadratic import QuadraticPatch
        
        q = QuadraticPatch(
            a=Fraction(1), b=Fraction(1), c=Fraction(0),
            d=Fraction(0), e=Fraction(0), f=Fraction(0)
        )
        # At (1, 0): minimum of u²+v²? No, minimum is at (0,0)
        # At (1, 0): f_u = 2, f_v = 0, f_uu = 2
        result = curvature_from_quadratic(
            q.a, q.b, q.c, q.d, q.e, at_u=1.0, at_v=0.0
        )
        assert abs(result['kappa'] - 1.0) < 1e-10
        print(f"  κ = {result['kappa']:.6f}, case = {result['case']}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 6: Extremum detection at origin
    print("\nTest 6: Extremum detection at origin...")
    try:
        from quadratic import QuadraticPatch
        
        q = QuadraticPatch(
            a=Fraction(1), b=Fraction(1), c=Fraction(0),
            d=Fraction(0), e=Fraction(0), f=Fraction(0)
        )
        result = curvature_from_quadratic(
            q.a, q.b, q.c, q.d, q.e, at_u=0.0, at_v=0.0
        )
        assert result['kappa'] == float('inf')
        assert result['case'] == 'B2'
        print(f"  κ = {result['kappa']}, case = {result['case']}")
        print(f"  {result['message']}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 7: Regular point on parabola
    print("\nTest 7: Regular point on parabola...")
    try:
        # f(u,v) = u² - v, level set u² = v (parabola)
        # At (0,0): f_u=0, f_v=-1, f_uu=2
        # κ = |2/(-1)| = 2
        kappa, case, msg = compute_curvature(0, -1, 2, 0, 0)
        assert abs(kappa - 2.0) < 1e-10
        assert case == CurvatureCase.CASE_A
        print(f"  {msg}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 8: Near-zero detection
    print("\nTest 8: Near-zero f_v detection...")
    try:
        kappa, case, msg = compute_curvature(1, 1e-15, 2, 0, 1, eps=1e-12)
        # f_v is below eps → should use full formula
        assert case != CurvatureCase.CASE_A
        print(f"  {msg}")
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
        print("\n✅ ALL CURVATURE TESTS PASSED")
        print("   Case A, B1, B2, B3 all working.")
        print("   Extremum detection correct.")
        print("   Ready for optimization modules.")
    else:
        print(f"\n❌ {failed} TEST(S) FAILED")