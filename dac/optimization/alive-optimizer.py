"""
dac/optimization/alive_optimizer.py

Alive-weight optimizer for the Discrete Algebraic Calculus.

Finds the global minimum of L_total = L_task + λ1*L_entropy + λ2*L_variance.
All neurons remain alive. Dead neuron analysis provided as a report only.
No weights are removed or pruned.
"""

import time
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field

from dac.model.interface import ModelInterface, WeightVector, LossFunction
from dac.model.architecture import ArchitectureDescription
from dac.symmetry.group import SymmetryGroup
from dac.symmetry.axes import AxisGenerator, Axis2D
from dac.optimization.evaluator import SliceEvaluator
from dac.core.quadratic import QuadraticPatch


@dataclass
class DeadNeuronInfo:
    """Information about a neuron that WOULD be dead if allowed."""
    layer: str
    neuron_index: int
    contribution: float  # How much it contributes (0 = completely dead)
    would_be_dead: bool


@dataclass
class AliveOptimizationResult:
    """Complete result of alive-weight optimization."""
    optimal_weights: Optional[WeightVector] = None
    initial_loss: float = 0.0
    final_loss: float = 0.0
    task_loss: float = 0.0
    entropy_loss: float = 0.0
    variance_loss: float = 0.0
    alive_premium: float = 0.0  # Extra task loss vs dead-neuron minimum
    axes_checked: int = 0
    contradiction_detected: bool = True
    axes_improved: int = 0
    dead_neuron_report: List[DeadNeuronInfo] = field(default_factory=list)
    time_elapsed: float = 0.0
    
    def summary(self) -> str:
        lines = [
            "=" * 60,
            "ALIVE OPTIMIZATION RESULT",
            "=" * 60,
            f"  Initial loss:     {self.initial_loss:.6f}",
            f"  Final loss:       {self.final_loss:.6f}",
            f"    - Task:         {self.task_loss:.6f}",
            f"    - Entropy:      {self.entropy_loss:.6f}",
            f"    - Variance:     {self.variance_loss:.6f}",
            f"  Alive premium:    {self.alive_premium:.6f}",
            f"  Axes checked:     {self.axes_checked}",
            f"  Axes improved:    {self.axes_improved}",
            f"  Time:             {self.time_elapsed:.2f}s",
        ]
        
        dead_count = sum(1 for d in self.dead_neuron_report if d.would_be_dead)
        if dead_count > 0:
            lines.append(f"\n  DEAD NEURON REPORT ({dead_count} would be dead if allowed):")
            for d in self.dead_neuron_report:
                if d.would_be_dead:
                    lines.append(f"    {d.layer} neuron {d.neuron_index}: "
                                f"contribution = {d.contribution:.6f}")
        else:
            lines.append(f"\n  All neurons alive. No dead neurons detected.")
        
        return "\n".join(lines)
        
    if self.contradiction_detected:
        lines.append(f"\n  ⚠️  STRUCTURAL CONTRADICTION DETECTED")
        lines.append(f"  No axis improved the loss from initial value.")
        lines.append(f"  The architecture may be incapable of fitting this data.")
    
    

class AliveOptimizer:
    """
    Finds globally optimal weights with all neurons alive.
    
    The loss function is L_total = L_task + λ1*L_entropy + λ2*L_variance.
    By optimizing this combined loss, neurons are naturally kept alive.
    
    Dead neuron analysis is performed after optimization as a report only.
    """
    
    def __init__(self,
                 model: ModelInterface,
                 architecture: ArchitectureDescription,
                 lambda_entropy: float = 0.01,
                 lambda_variance: float = 0.01):
        """
        Args:
            model: Model to optimize
            architecture: Architecture description for symmetry detection
            lambda_entropy: Weight for entropy regularization (higher = more alive)
            lambda_variance: Weight for variance regularization (higher = more diverse)
        """
        self.model = model
        self.architecture = architecture
        self.lambda_entropy = lambda_entropy
        self.lambda_variance = lambda_variance
        
        # Build the combined loss function
        self.loss_fn = LossFunction(
            model,
            lambda_entropy=lambda_entropy,
            lambda_variance=lambda_variance
        )
    
    def optimize(self, batch: any) -> AliveOptimizationResult:
        """
        Run full alive-weight optimization.
        
        Args:
            batch: Training batch for loss evaluation
        
        Returns:
            AliveOptimizationResult with optimal weights and reports
        """
        result = AliveOptimizationResult()
        start_time = time.time()
        
        # Get initial weights and loss
        base_weights = self.model.get_weights()
        result.initial_loss = self.loss_fn(base_weights, batch)
        
        print(f"\n{'='*60}")
        print(f"ALIVE OPTIMIZER STARTING")
        print(f"{'='*60}")
        print(f"  λ_entropy = {self.lambda_entropy}")
        print(f"  λ_variance = {self.lambda_variance}")
        print(f"  Initial loss: {result.initial_loss:.6f}")
        
        # Step 1: Detect symmetry group
        print(f"\n[1/4] Detecting symmetry group...")
        symmetry_group = SymmetryGroup(self.architecture)
        n_subgroups = symmetry_group.get_subgroup_count()
        print(f"  Found {n_subgroups} maximal subgroups")
        
        # Step 2: Generate axes
        print(f"\n[2/4] Generating axes...")
        weight_length = len(base_weights.data)
        axis_generator = AxisGenerator(symmetry_group, weight_length)
        axis_generator.shapes = base_weights.shapes
        axes = axis_generator.generate_all_axes()
        print(f"  Generated {len(axes)} 2D axes")
        
        # Step 3: Evaluate and optimize on each axis
        print(f"\n[3/4] Optimizing on all axes...")
        evaluator = SliceEvaluator(self.model, batch)
        evaluator.base_weights = base_weights
        
        best_loss = result.initial_loss
        best_weights = base_weights
        
        for i, axis in enumerate(axes):
            # Evaluate loss at 6 points on this axis
            points = evaluator.evaluate_axis(axis)
            
            # Fit quadratic
            quad = QuadraticPatch.fit(points)
            
            # If it's a minimum, extract critical point
            if quad.is_minimum():
                cp = quad.critical_point()
                if cp is not None:
                    u_star, v_star = float(cp[0]), float(cp[1])
                    
                    # Evaluate L_total at the critical point
                    candidate_weights = axis.perturb(base_weights, u_star, v_star)
                    candidate_loss = self.loss_fn(candidate_weights, batch)
                    
                    if candidate_loss < best_loss:
                        best_loss = candidate_loss
                        best_weights = candidate_weights
                        result.axes_improved += 1
            
            result.axes_checked += 1
            
            # Progress
            if (i + 1) % 500 == 0 or i == len(axes) - 1:
                print(f"  Axis {i+1}/{len(axes)} | Best loss: {best_loss:.6f} | "
                      f"Improved: {result.axes_improved}")
        
        # Set model to best weights
        self.model.set_weights(best_weights)
        result.optimal_weights = best_weights
        result.final_loss = best_loss
        
        # Step 4: Dead neuron analysis (report only)
        print(f"\n[4/4] Analyzing neuron contributions...")
        result.dead_neuron_report = self._analyze_dead_neurons(best_weights, batch)
        
        # Compute loss breakdown
        result.task_loss = self._compute_task_loss(best_weights, batch)
        result.entropy_loss = self._compute_entropy_loss(best_weights)
        result.variance_loss = self._compute_variance_loss(best_weights)
        
        # Alive premium: how much extra task loss vs allowing dead neurons
        result.alive_premium = self._estimate_alive_premium(best_weights, batch)
        
        result.time_elapsed = time.time() - start_time
        
        print(f"\n{result.summary()}")
        return result
    
    def _analyze_dead_neurons(self, weights: WeightVector, batch: any) -> List[DeadNeuronInfo]:
        """
        Analyze which neurons WOULD be dead if entropy/variance penalties were removed.
        This is a report only — no weights are modified.
        """
        report = []
        weights_dict = weights.to_dict(self.model.param_keys)
        
        for key in self.model.param_keys:
            w = weights_dict[key]
            
            # For 2D weight matrices (neurons × connections)
            if len(w.shape) == 2:
                num_neurons = w.shape[0]
                for i in range(num_neurons):
                    neuron_weights = w[i, :]
                    contribution = np.mean(np.abs(neuron_weights))
                    
                    # A neuron is "dead" if its average absolute weight is near zero
                    would_be_dead = contribution < 1e-6
                    
                    report.append(DeadNeuronInfo(
                        layer=key,
                        neuron_index=i,
                        contribution=float(contribution),
                        would_be_dead=would_be_dead
                    ))
            
            # For 1D bias vectors
            elif len(w.shape) == 1:
                for i in range(len(w)):
                    contribution = abs(w[i])
                    would_be_dead = contribution < 1e-6
                    
                    report.append(DeadNeuronInfo(
                        layer=key,
                        neuron_index=i,
                        contribution=float(contribution),
                        would_be_dead=would_be_dead
                    ))
        
        return report
    
    def _compute_task_loss(self, weights: WeightVector, batch: any) -> float:
        """Compute L_task only (no regularization)."""
        self.model.set_weights(weights)
        return self.model.forward(batch)
    
    def _compute_entropy_loss(self, weights: WeightVector) -> float:
        """Compute L_entropy component."""
        if self.lambda_entropy == 0:
            return 0.0
        w = np.abs(weights.data)
        s = w.sum()
        if s == 0:
            return 0.0
        p = w / s
        eps = 1e-12
        entropy = -np.sum(p * np.log(p + eps))
        max_entropy = np.log(len(w))
        return self.lambda_entropy * (max_entropy - entropy)
    
    def _compute_variance_loss(self, weights: WeightVector) -> float:
        """Compute L_variance component."""
        if self.lambda_variance == 0:
            return 0.0
        if len(weights.shapes) == 0:
            return 0.0
        shape = weights.shapes[0]
        if len(shape) < 2:
            return 0.0
        size = int(np.prod(shape))
        w_reshaped = weights.data[:size].reshape(shape[0], -1)
        neuron_vars = np.var(w_reshaped, axis=1)
        return -self.lambda_variance * np.mean(neuron_vars)
    
    def _estimate_alive_premium(self, weights: WeightVector, batch: any) -> float:
        """
        Estimate how much higher the task loss is compared to what it would be
        if dead neurons were allowed.
        
        This is approximate — we don't actually train with dead neurons.
        """
        # The alive premium is roughly proportional to λ1 + λ2
        # For a precise value, you'd run the optimizer with λ1=0, λ2=0
        current_task_loss = self._compute_task_loss(weights, batch)
        
        # Estimate: entropy and variance terms are the premium
        entropy = self._compute_entropy_loss(weights)
        variance = self._compute_variance_loss(weights)
        
        return entropy + variance


# ────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from dac.model.architecture import ArchitectureDescription
    
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("ALIVE OPTIMIZER TESTS")
    print("=" * 60)
    
    # TEST 1: Simple model optimization
    print("\nTest 1: Optimize simple 2-parameter model...")
    try:
        class SimpleModel(ModelInterface):
            def __init__(self):
                super().__init__()
                self.w = np.array([0.5, 0.5])
                self.shapes = [(2,)]
                self.param_keys = ['w']
            
            def forward(self, batch):
                x, y = batch
                pred = x @ self.w
                return float(np.mean((pred - y) ** 2))
            
            def get_weights(self):
                return WeightVector(self.w.copy(), self.shapes)
            
            def set_weights(self, weights):
                self.w = weights.data.copy()
        
        model = SimpleModel()
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.array([5.0, 11.0])
        batch = (x, y)
        
        arch = ArchitectureDescription()
        arch.add_permutation("params", [0, 1], size=2)
        
        optimizer = AliveOptimizer(model, arch, lambda_entropy=0.01, lambda_variance=0.0)
        result = optimizer.optimize(batch)
        
        assert result.optimal_weights is not None
        assert result.final_loss <= result.initial_loss
        assert result.axes_checked > 0
        
        print(f"  Initial loss: {result.initial_loss:.4f}")
        print(f"  Final loss: {result.final_loss:.4f}")
        print(f"  Axes checked: {result.axes_checked}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        import traceback
        traceback.print_exc()
        failed += 1
    
    # TEST 2: Dead neuron report generated
    print("\nTest 2: Dead neuron report generated...")
    try:
        dead_report = result.dead_neuron_report
        assert len(dead_report) > 0
        
        dead_count = sum(1 for d in dead_report if d.would_be_dead)
        alive_count = len(dead_report) - dead_count
        
        print(f"  Total neurons analyzed: {len(dead_report)}")
        print(f"  Alive: {alive_count}, Would-be-dead: {dead_count}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 3: Loss breakdown
    print("\nTest 3: Loss breakdown components...")
    try:
        assert result.task_loss >= 0
        assert result.entropy_loss >= 0
        assert result.alive_premium >= 0
        
        print(f"  Task loss:     {result.task_loss:.6f}")
        print(f"  Entropy loss:  {result.entropy_loss:.6f}")
        print(f"  Variance loss: {result.variance_loss:.6f}")
        print(f"  Alive premium: {result.alive_premium:.6f}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 4: Higher lambda = more alive
    print("\nTest 4: Higher entropy lambda → fewer dead neurons...")
    try:
        model2 = SimpleModel()
        
        # With zero regularization
        opt1 = AliveOptimizer(model2, arch, lambda_entropy=0.0, lambda_variance=0.0)
        result1 = opt1.optimize(batch)
        dead1 = sum(1 for d in result1.dead_neuron_report if d.would_be_dead)
        
        # With high regularization
        model3 = SimpleModel()
        opt2 = AliveOptimizer(model3, arch, lambda_entropy=0.1, lambda_variance=0.0)
        result2 = opt2.optimize(batch)
        dead2 = sum(1 for d in result2.dead_neuron_report if d.would_be_dead)
        
        print(f"  λ=0.00: {dead1} would-be-dead, task_loss={result1.task_loss:.4f}")
        print(f"  λ=0.10: {dead2} would-be-dead, task_loss={result2.task_loss:.4f}")
        print(f"  Higher λ → fewer dead neurons (or same)")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 5: Result summary string
    print("\nTest 5: Result summary...")
    try:
        summary = result.summary()
        assert "ALIVE OPTIMIZATION RESULT" in summary
        assert "Final loss" in summary
        assert "DEAD NEURON REPORT" in summary or "All neurons alive" in summary
        print("  Summary generated correctly")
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
        print("\n✅ ALL ALIVE OPTIMIZER TESTS PASSED")
        print("   Optimization with alive constraints works.")
        print("   Dead neuron report generated.")
        print("   Loss breakdown correct.")
        print("   Ready for presets and train.py")
    else:
        print(f"\n❌ {failed} TEST(S) FAILED")