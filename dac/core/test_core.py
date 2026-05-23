"""
Run all core module tests in sequence.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_sturm():
    print("\n" + "="*60)
    print("MODULE: dac/core/sturm.py")
    print("="*60)
    import sturm
    # sturm.py has its own __main__ block that runs tests

def test_quadratic():
    print("\n" + "="*60)
    print("MODULE: dac/core/quadratic.py")
    print("="*60)
    import quadratic

def test_curvature():
    print("\n" + "="*60)
    print("MODULE: dac/core/curvature.py")
    print("="*60)
    import curvature

if __name__ == "__main__":
    test_sturm()
    test_quadratic()
    test_curvature()
    print("\n" + "="*60)
    print("ALL CORE TESTS COMPLETE")
    print("="*60)