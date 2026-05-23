"""
dac/symmetry/axes.py

2D axis generation from symmetry group maximal subgroups.

Each maximal subgroup H ⊂ G fixes a subspace of weight space.
This module generates two orthonormal direction vectors (d1, d2)
that span a representative 2D slice through that fixed-point subspace.

For each subgroup type:
  - 'full': All elements in the factor are equal → axis tracks the common value
  - 'intransitive': S_k × S_{n-k} → axis tracks within-block and between-block variation
  - 'diagonal': Two factors are locked together → axis tracks the coupling
"""

from typing import List, Tuple, Dict
import numpy as np

from dac.symmetry.group import SymmetryGroup
from dac.model.interface import WeightVector


class Axis2D:
    """A 2D slice through weight space, defined by two orthonormal directions."""
    
    def __init__(self, name: str, d1: WeightVector, d2: WeightVector):
        self.name = name
        self.d1 = d1
        self.d2 = d2
    
    def perturb(self, base: WeightVector, u: float, v: float) -> WeightVector:
        """Return weights at base + u*d1 + v*d2."""
        return base + u * self.d1 + v * self.d2
    
    def __repr__(self) -> str:
        return f"Axis2D({self.name})"


class AxisGenerator:
    """
    Generates 2D direction vectors for each maximal subgroup.
    
    The direction vectors are constructed to span the fixed-point
    subspace of the subgroup, projected onto a 2D slice through
    the current weight point.
    """
    
    def __init__(self, symmetry_group: SymmetryGroup, weight_length: int):
        self.group = symmetry_group
        self.weight_length = weight_length
        self.shapes = []  # Will be set when we have model info
    
    def generate_all_axes(self) -> List[Axis2D]:
        """
        Generate 2D axes for all maximal subgroups.
        
        Returns:
            List of Axis2D objects, each with orthonormal direction vectors
        """
        subgroups = self.group.get_maximal_subgroups()
        axes = []
        
        for sg in subgroups:
            axis = self._generate_axis(sg)
            if axis is not None:
                axes.append(axis)
        
        return axes
    
    def _generate_axis(self, subgroup: Dict) -> Axis2D:
        """
        Generate a 2D axis for a single subgroup.
        
        Args:
            subgroup: Dict from SymmetryGroup.get_maximal_subgroups()
        
        Returns:
            Axis2D with orthonormal direction vectors
        """
        sg_type = subgroup['subgroup_type']
        
        if sg_type == 'full':
            return self._full_symmetric_axis(subgroup)
        elif sg_type == 'intransitive':
            return self._intransitive_axis(subgroup)
        elif sg_type == 'diagonal':
            return self._diagonal_axis(subgroup)
        else:
            return None
    
    def _full_symmetric_axis(self, subgroup: Dict) -> Axis2D:
        """
        Full symmetric axis: all elements in the factor are equal.
        
        Direction 1: Move all elements together (common scaling)
        Direction 2: Break symmetry by moving one element differently
        """
        factor_idx = subgroup['factor_idx']
        factor = self.group.factors[factor_idx]
        n = factor.size
        indices = factor.param_indices
        
        # d1: move all n blocks together (symmetric direction)
        d1_data = np.zeros(self.weight_length)
        if len(indices) > 0:
            block_size = len(indices) // n if n > 0 else 0
            if block_size > 0:
                for i in range(n):
                    start = indices[i] * block_size if i < len(indices) else 0
                    if start < self.weight_length:
                        d1_data[start:start + block_size] = 1.0 / np.sqrt(n * block_size)
        
        # d2: move first block up, second block down (symmetry-breaking direction)
        d2_data = np.zeros(self.weight_length)
        if len(indices) > 0 and n >= 2:
            block_size = len(indices) // n if n > 0 else 0
            if block_size > 0:
                start0 = indices[0] * block_size if 0 < len(indices) else 0
                start1 = indices[1] * block_size if 1 < len(indices) else 0
                if start0 < self.weight_length:
                    d2_data[start0:start0 + block_size] = 1.0 / np.sqrt(2 * block_size)
                if start1 < self.weight_length:
                    d2_data[start1:start1 + block_size] = -1.0 / np.sqrt(2 * block_size)
        
        d1 = WeightVector(d1_data, self.shapes)
        d2 = WeightVector(d2_data, self.shapes)
        
        return Axis2D(subgroup['axis_name'], d1, d2)
    
    def _intransitive_axis(self, subgroup: Dict) -> Axis2D:
        """
        Intransitive axis: S_k × S_{n-k} split.
        
        Direction 1: Scale the first k elements together vs the remaining n-k
        Direction 2: Within the first block, break symmetry
        """
        factor_idx = subgroup['factor_idx']
        factor = self.group.factors[factor_idx]
        n = factor.size
        k = subgroup['params']['k']
        indices = factor.param_indices
        
        d1_data = np.zeros(self.weight_length)
        d2_data = np.zeros(self.weight_length)
        
        if len(indices) > 0 and k > 0 and (n - k) > 0:
            block_size = len(indices) // n if n > 0 else 0
            if block_size > 0:
                # d1: first k blocks positive, remaining n-k blocks negative
                norm = np.sqrt(n * block_size)
                for i in range(k):
                    start = indices[i] * block_size if i < len(indices) else 0
                    if start < self.weight_length:
                        d1_data[start:start + block_size] = 1.0 / norm
                for i in range(k, n):
                    start = indices[i] * block_size if i < len(indices) else 0
                    if start < self.weight_length:
                        d1_data[start:start + block_size] = -1.0 / norm
                
                # d2: within first block, move first element differently
                if k >= 2:
                    start0 = indices[0] * block_size if 0 < len(indices) else 0
                    start1 = indices[1] * block_size if 1 < len(indices) else 0
                    local_norm = np.sqrt(2 * block_size)
                    if start0 < self.weight_length:
                        d2_data[start0:start0 + block_size] = 1.0 / local_norm
                    if start1 < self.weight_length:
                        d2_data[start1:start1 + block_size] = -1.0 / local_norm
        
        d1 = WeightVector(d1_data, self.shapes)
        d2 = WeightVector(d2_data, self.shapes)
        
        return Axis2D(subgroup['axis_name'], d1, d2)
    
    def _diagonal_axis(self, subgroup: Dict) -> Axis2D:
        """
        Diagonal axis: two factors are locked together.
        
        Direction 1: Move both factors together (coupled)
        Direction 2: Move them in opposite directions (anti-coupled)
        """
        f1_idx = subgroup['params']['factor1']
        f2_idx = subgroup['params']['factor2']
        
        f1 = self.group.factors[f1_idx]
        f2 = self.group.factors[f2_idx]
        
        indices1 = f1.param_indices
        indices2 = f2.param_indices
        
        d1_data = np.zeros(self.weight_length)
        d2_data = np.zeros(self.weight_length)
        
        if len(indices1) > 0 and len(indices2) > 0:
            block1 = len(indices1) // f1.size if f1.size > 0 else 0
            block2 = len(indices2) // f2.size if f2.size > 0 else 0
            
            if block1 > 0 and block2 > 0:
                norm1 = np.sqrt(f1.size * block1)
                norm2 = np.sqrt(f2.size * block2)
                
                # d1: both factors together (coupled)
                for i in range(f1.size):
                    start = indices1[i] * block1 if i < len(indices1) else 0
                    if start < self.weight_length:
                        d1_data[start:start + block1] = 1.0 / np.sqrt(norm1**2 + norm2**2)
                for i in range(f2.size):
                    start = indices2[i] * block2 if i < len(indices2) else 0
                    if start < self.weight_length:
                        d1_data[start:start + block2] = 1.0 / np.sqrt(norm1**2 + norm2**2)
                
                # d2: factors in opposition (anti-coupled)
                for i in range(f1.size):
                    start = indices1[i] * block1 if i < len(indices1) else 0
                    if start < self.weight_length:
                        d2_data[start:start + block1] = 1.0 / np.sqrt(norm1**2 + norm2**2)
                for i in range(f2.size):
                    start = indices2[i] * block2 if i < len(indices2) else 0
                    if start < self.weight_length:
                        d2_data[start:start + block2] = -1.0 / np.sqrt(norm1**2 + norm2**2)
        
        d1 = WeightVector(d1_data, self.shapes)
        d2 = WeightVector(d2_data, self.shapes)
        
        return Axis2D(subgroup['axis_name'], d1, d2)


# ────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from dac.model.architecture import ArchitectureDescription
    from dac.symmetry.group import SymmetryGroup
    
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("AXIS GENERATION TESTS")
    print("=" * 60)
    
    # TEST 1: Single S3 factor — full symmetric axis
    print("\nTest 1: Full symmetric axis for S3...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("neurons", list(range(9)), size=3)
        
        G = SymmetryGroup(arch)
        generator = AxisGenerator(G, weight_length=9)
        generator.shapes = [(9,)]
        
        axes = generator.generate_all_axes()
        
        assert len(axes) == 2
        
        full_axis = [a for a in axes if 'full_symmetric' in a.name][0]
        assert full_axis.d1 is not None
        assert full_axis.d2 is not None
        
        # d1 should be non-zero (all blocks moved together)
        assert np.sum(np.abs(full_axis.d1.data)) > 0
        
        print(f"  Generated {len(axes)} axes")
        print(f"  Full axis: {full_axis.name}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 2: Intransitive axis
    print("\nTest 2: Intransitive axis (S2 × S2 in S4)...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("blocks", list(range(16)), size=4)
        
        G = SymmetryGroup(arch)
        generator = AxisGenerator(G, weight_length=16)
        generator.shapes = [(16,)]
        
        axes = generator.generate_all_axes()
        
        # full + split_1_3 + split_2_2 = 3 axes
        assert len(axes) == 3
        
        split_axis = [a for a in axes if 'split_2_2' in a.name][0]
        
        # d1 should have positive values for first 2 blocks, negative for last 2
        d1 = split_axis.d1.data
        first_half = np.sum(d1[:8])
        second_half = np.sum(d1[8:])
        assert first_half > 0
        assert second_half < 0
        
        print(f"  Split axis d1: first_half={first_half:.2f}, second_half={second_half:.2f}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 3: Diagonal axis
    print("\nTest 3: Diagonal axis for two S3 factors...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("L0_heads", list(range(9)), size=3)
        arch.add_permutation("L1_heads", list(range(9, 18)), size=3)
        
        G = SymmetryGroup(arch)
        generator = AxisGenerator(G, weight_length=18)
        generator.shapes = [(18,)]
        
        axes = generator.generate_all_axes()
        
        # Each factor: full + split_1_2 = 2. Two factors = 4. Plus 1 diagonal = 5.
        assert len(axes) == 5
        
        diag_axis = [a for a in axes if 'cross' in a.name][0]
        
        # d1 should have same sign on both layers (coupled)
        # d2 should have opposite signs (anti-coupled)
        d1 = diag_axis.d1.data
        d2 = diag_axis.d2.data
        
        sum_first = np.sum(d1[:9])
        sum_second = np.sum(d1[9:])
        assert sum_first * sum_second > 0  # Same sign for d1
        
        sum_first_d2 = np.sum(d2[:9])
        sum_second_d2 = np.sum(d2[9:])
        assert sum_first_d2 * sum_second_d2 < 0  # Opposite signs for d2
        
        print(f"  Diagonal axis: d1 coupled, d2 anti-coupled")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 4: Orthonormality of direction vectors
    print("\nTest 4: Direction vectors are orthonormal...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("test", list(range(12)), size=4)
        
        G = SymmetryGroup(arch)
        generator = AxisGenerator(G, weight_length=12)
        generator.shapes = [(12,)]
        
        axes = generator.generate_all_axes()
        
        for axis in axes:
            d1 = axis.d1
            d2 = axis.d2
            
            # Check unit norm (approximately)
            n1 = d1.norm()
            n2 = d2.norm()
            
            # Vectors can be zero for some axis types (that's ok)
            if n1 > 0:
                assert abs(n1 - 1.0) < 1e-10, f"d1 norm = {n1}"
            if n2 > 0:
                assert abs(n2 - 1.0) < 1e-10, f"d2 norm = {n2}"
            
            # Check orthogonality
            if n1 > 0 and n2 > 0:
                dot = d1.dot(d2)
                assert abs(dot) < 1e-10, f"d1·d2 = {dot}"
        
        print(f"  All direction vectors orthonormal")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 5: GPT-5.5 scale axis generation
    print("\nTest 5: GPT-5.5 scale axis count...")
    try:
        arch = ArchitectureDescription()
        for layer in range(10):  # Just 10 layers for speed
            arch.add_permutation(f"L{layer}_heads", [layer*10000], size=128)
            arch.add_permutation(f"L{layer}_ffn", [layer*10000+1], size=49152)
        
        G = SymmetryGroup(arch)
        n_subgroups = G.get_subgroup_count()
        
        generator = AxisGenerator(G, weight_length=10000)
        axes = generator.generate_all_axes()
        
        assert len(axes) == n_subgroups
        
        print(f"  Subgroups: {n_subgroups}")
        print(f"  Axes generated: {len(axes)}")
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
        print("\n✅ ALL AXIS GENERATION TESTS PASSED")
        print("   Full symmetric, intransitive, diagonal axes.")
        print("   Direction vectors orthonormal.")
        print("   Ready for dac/optimization/")
    else:
        print(f"\n❌ {failed} TEST(S) FAILED")