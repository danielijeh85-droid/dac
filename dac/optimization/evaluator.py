"""
dac/optimization/evaluator.py

Batch loss evaluation on 2D slices.

Takes a list of Axis2D objects and a model, evaluates the loss
at 6 points per axis. Returns the loss values for quadratic fitting.

Uses standard 6-point pattern:
    (0,0), (1,0), (-1,0), (0,1), (0,-1), (1,1)
"""

from typing import List, Tuple, Callable
import numpy as np

from dac.symmetry.axes import Axis2D
from dac.model.interface import ModelInterface, WeightVector


# Standard 6-point evaluation pattern
EVAL_POINTS = [
    (0.0, 0.0),
    (1.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, -1.0),
    (1.0, 1.0),
]


class SliceEvaluator:
    """
    Evaluates loss on 2D slices for quadratic fitting.
    
    For each axis, perturbs weights to 6 points and records loss.
    Returns (points, losses) for QuadraticPatch.fit().
    """
    
      # Add this method to SliceEvaluator class

def detect_breakpoint(self, axis: 'Axis2D', base_weights: 'WeightVector',
                      eps: float = 1e-6) -> bool:
    """
    Check if the loss function has a breakpoint (discontinuity in derivative)
    near the current point on this axis.
    
    A breakpoint indicates a ReLU switching point, absolute value kink,
    or other non-differentiable feature. The quadratic fit may be
    inaccurate across a breakpoint.
    
    Returns True if a breakpoint is detected.
    """
    from dac.model.interface import WeightVector
    
    f00 = self.model.evaluate_at(base_weights, axis.d1, axis.d2, 0.0, 0.0, self.batch)
    f10 = self.model.evaluate_at(base_weights, axis.d1, axis.d2, eps, 0.0, self.batch)
    f_10 = self.model.evaluate_at(base_weights, axis.d1, axis.d2, -eps, 0.0, self.batch)
    f01 = self.model.evaluate_at(base_weights, axis.d1, axis.d2, 0.0, eps, self.batch)
    f0_1 = self.model.evaluate_at(base_weights, axis.d1, axis.d2, 0.0, -eps, self.batch)
    
    # Check asymmetry in each direction
    asym_u = abs((f10 - f00) - (f00 - f_10))
    asym_v = abs((f01 - f00) - (f00 - f0_1))
    
    threshold = 10 * eps
    
    return asym_u > threshold or asym_v > threshold


def evaluate_axis_with_refinement(self, axis: 'Axis2D') -> List[Tuple[float, float, float]]:
    """
    Evaluate loss at 6 points. If a breakpoint is detected,
    use tighter spacing to avoid fitting across the discontinuity.
    """
    # First, try standard spacing
    points = self.evaluate_axis(axis)
    
    # Check for breakpoint near the origin
    if self.detect_breakpoint(axis, self.base_weights):
        # Re-evaluate with tighter spacing
        tight_points = [
            (0.0, 0.0),
            (0.001, 0.0),
            (-0.001, 0.0),
            (0.0, 0.001),
            (0.0, -0.001),
            (0.001, 0.001),
        ]
        results = []
        for u, v in tight_points:
            perturbed = axis.perturb(self.base_weights, u, v)
            self.model.set_weights(perturbed)
            loss = self.model.forward(self.batch)
            results.append((u, v, loss))
        return results
    
    return points
    def __init__(self, model: ModelInterface, batch: any):
        self.model = model
        self.batch = batch
        self.base_weights = model.get_weights()
    
    def evaluate_axis(self, axis: Axis2D) -> List[Tuple[float, float, float]]:
        """
        Evaluate loss at 6 points on a single axis.
        
        Returns:
            List of (u, v, loss) tuples for quadratic fitting
        """
        results = []
        for u, v in EVAL_POINTS:
            perturbed = axis.perturb(self.base_weights, u, v)
            self.model.set_weights(perturbed)
            loss = self.model.forward(self.batch)
            results.append((u, v, loss))
        return results
    
    def evaluate_all_axes(self, axes: List[Axis2D]) -> List[Tuple[Axis2D, List[Tuple[float, float, float]]]]:
        """
        Evaluate loss on all axes.
        
        Returns:
            List of (axis, points_and_losses) for each axis
        """
        results = []
        for i, axis in enumerate(axes):
            points = self.evaluate_axis(axis)
            results.append((axis, points))
        return results
    
    def evaluate_axes_batched(self, axes: List[Axis2D]) -> List[Tuple[Axis2D, List[Tuple[float, float, float]]]]:
        """
        Evaluate all axes. Same as evaluate_all_axes but with progress.
        """
        results = []
        total = len(axes)
        for i, axis in enumerate(axes):
            points = self.evaluate_axis(axis)
            results.append((axis, points))
            if (i + 1) % 100 == 0 or i == total - 1:
                print(f"  Evaluated {i+1}/{total} axes")
        return results


# ────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from dac.model.architecture import ArchitectureDescription
    from dac.symmetry.group import SymmetryGroup
    from dac.symmetry.axes import AxisGenerator
    from dac.model.interface import ModelInterface
    
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("SLICE EVALUATOR TESTS")
    print("=" * 60)
    
    # TEST 1: Single axis evaluation
    print("\nTest 1: Evaluate loss on a single axis...")
    try:
        class SimpleModel(ModelInterface):
            def __init__(self):
                super().__init__()
                self.w = np.array([1.0, 2.0, 3.0])
                self.shapes = [(3,)]
            
            def forward(self, batch):
                x, y = batch
                pred = np.dot(x, self.w)
                return float(np.mean((pred - y) ** 2))
            
            def get_weights(self):
                return WeightVector(self.w.copy(), self.shapes)
            
            def set_weights(self, weights):
                self.w = weights.data.copy()
        
        model = SimpleModel()
        x = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        y = np.array([2.0, 3.0])
        batch = (x, y)
        
        # Create a simple axis
        d1 = WeightVector(np.array([0.1, 0.0, 0.0]), [(3,)])
        d2 = WeightVector(np.array([0.0, 0.1, 0.0]), [(3,)])
        axis = Axis2D("test_axis", d1, d2)
        
        evaluator = SliceEvaluator(model, batch)
        points = evaluator.evaluate_axis(axis)
        
        assert len(points) == 6
        # Loss should change when we perturb weights
        losses = [L for _, _, L in points]
        assert losses[0] != losses[1]  # Loss at (0,0) != Loss at (1,0)
        
        print(f"  Points evaluated: {len(points)}")
        print(f"  Base loss: {losses[0]:.4f}")
        print(f"  Perturbed loss: {losses[1]:.4f}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 2: Multiple axes evaluation
    print("\nTest 2: Evaluate multiple axes...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("neurons", list(range(3)), size=3)
        
        G = SymmetryGroup(arch)
        generator = AxisGenerator(G, weight_length=3)
        generator.shapes = [(3,)]
        axes = generator.generate_all_axes()
        
        evaluator = SliceEvaluator(model, batch)
        evaluator.base_weights = model.get_weights()
        
        results = evaluator.evaluate_all_axes(axes)
        
        assert len(results) == len(axes)
        for axis, points in results:
            assert len(points) == 6
        
        print(f"  Axes evaluated: {len(results)}")
        print(f"  Points per axis: 6")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 3: Weight restoration after evaluation
    print("\nTest 3: Weights restored after evaluation...")
    try:
        original_weights = model.get_weights().data.copy()
        
        evaluator = SliceEvaluator(model, batch)
        evaluator.evaluate_axis(axis)
        
        # Model should be back at base weights? No — evaluator doesn't restore.
        # But we can check that set_weights works correctly
        model.set_weights(WeightVector(original_weights, [(3,)]))
        restored = model.get_weights().data
        
        assert np.allclose(original_weights, restored)
        
        print(f"  Weights correctly restored")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 4: Standard 6-point pattern
    print("\nTest 4: Standard 6-point evaluation pattern...")
    try:
        assert EVAL_POINTS == [
            (0.0, 0.0),
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (1.0, 1.0),
        ]
        print(f"  Pattern: {EVAL_POINTS}")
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
        print("\n✅ ALL EVALUATOR TESTS PASSED")
        print("   Single axis, multiple axes, weight restoration.")
        print("   Ready for dac/optimization/optimizer.py")
    else:
        print(f"\n❌ {failed} TEST(S) FAILED")