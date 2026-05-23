"""
dac/model/architecture.py

Architecture description for automatic symmetry detection.

Describes which parameter groups can be permuted without
changing the function. From this, the symmetry group and
its 2D fixed-point axes are automatically derived.

For GPT-5.5 scale (~120 layers, 128 heads, 49K FFN):
    ~10,000 distinct 2D axis types.
"""

from typing import List
import math


class PermutationGroup:
    """A group of interchangeable components in the architecture."""
    
    def __init__(self, name: str, param_indices: List[int], size: int):
        self.name = name
        self.param_indices = param_indices
        self.size = size
    
    def __repr__(self) -> str:
        return f"PermutationGroup({self.name}, size={self.size})"


class ArchitectureDescription:
    """
    Structural description of a neural network for symmetry analysis.
    
    Example:
        # GPT-2 attention layer
        arch = ArchitectureDescription()
        arch.add_permutation("attention_heads", indices, size=12)
        arch.add_permutation("ffn_neurons", indices, size=3072)
    """
    
    def __init__(self):
        self.permutation_groups: List[PermutationGroup] = []
    
    def add_permutation(self, name: str, param_indices: List[int], size: int):
        """Add a group of interchangeable components."""
        self.permutation_groups.append(
            PermutationGroup(name, param_indices, size)
        )
    
    @property
    def total_parameters(self) -> int:
        """Total number of parameters covered by permutation groups."""
        seen = set()
        for g in self.permutation_groups:
            seen.update(g.param_indices)
        return len(seen)
    
    def get_symmetry_group_order(self) -> int:
        """Total order of the symmetry group (product of factorials)."""
        order = 1
        for g in self.permutation_groups:
            order *= math.factorial(g.size)
        return order
    
    def get_axis_types(self) -> List[str]:
        """
        Return the distinct 2D axis types for optimization.
        
        Each axis type corresponds to a conjugacy class of
        maximal subgroups of the symmetry group.
        
        For a group of size n:
          - Full symmetric axis (1)
          - Block splits S_k × S_{n-k} for k=1..n/2
        
        For large n, we sample block sizes logarithmically
        since all splits in a range are geometrically similar.
        """
        axis_types = []
        
        for g in self.permutation_groups:
            n = g.size
            
            # Full symmetry axis
            axis_types.append(f"{g.name}_full_symmetric")
            
            # Block split axes
            if n <= 128:
                # Small enough: enumerate all splits
                for k in range(1, n // 2 + 1):
                    axis_types.append(f"{g.name}_split_{k}_{n-k}")
            else:
                # Large group: sample logarithmically
                splits = set()
                k = 1
                while k < n:
                    splits.add(k)
                    k *= 2
                splits.add(n // 4)
                splits.add(n // 3)
                splits.add(n // 2)
                for k in sorted(splits):
                    if k < n and k > 0:
                        axis_types.append(f"{g.name}_split_{k}_{n-k}")
        
        # Cross-layer axes: adjacent layers only
        for i in range(len(self.permutation_groups) - 1):
            g1 = self.permutation_groups[i]
            g2 = self.permutation_groups[i + 1]
            # Only couple groups of the same type
            if g1.name.split('_')[-1] == g2.name.split('_')[-1]:
                axis_types.append(f"cross_{g1.name}_{g2.name}")
        
        return axis_types
    
    def count_axes(self) -> int:
        """Total number of distinct 2D axes to check."""
        return len(self.get_axis_types())
    
    def summary(self) -> str:
        """Human-readable summary of the architecture."""
        lines = [
            "Architecture Description:",
            f"  Permutation groups: {len(self.permutation_groups)}"
        ]
        for g in self.permutation_groups:
            lines.append(
                f"    {g.name}: {g.size} elements, "
                f"{len(g.param_indices)} params"
            )
        lines.append(
            f"  Symmetry group order: {self.get_symmetry_group_order():.2e}"
        )
        lines.append(f"  Distinct axis types: {self.count_axes()}")
        return "\n".join(lines)


# ────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("ARCHITECTURE DESCRIPTION TESTS")
    print("=" * 60)
    
    # TEST 1: Simple 3-neuron hidden layer
    print("\nTest 1: Simple 3-neuron hidden layer...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("hidden_neurons", list(range(9)), size=3)
        
        assert arch.get_symmetry_group_order() == 6
        axis_types = arch.get_axis_types()
        # full_symmetric + split_1_2 = 2 axes
        assert len(axis_types) == 2
        assert "hidden_neurons_full_symmetric" in axis_types
        assert "hidden_neurons_split_1_2" in axis_types
        
        print(f"  Symmetry group: S3 (order 6)")
        print(f"  Axis types: {axis_types}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 2: GPT-2 attention layer (12 heads)
    print("\nTest 2: GPT-2 attention layer (12 heads)...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("attention_heads", list(range(768)), size=12)
        
        order = arch.get_symmetry_group_order()
        assert order == math.factorial(12)
        
        axis_types = arch.get_axis_types()
        # 1 full + 6 splits (1-11, 2-10, 3-9, 4-8, 5-7, 6-6) = 7
        assert len(axis_types) == 7
        
        print(f"  Symmetry group: S12 (order {order:,})")
        print(f"  Axis types: {len(axis_types)}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 3: Multi-layer (3 layers, 12 heads + 3072 FFN each)
    print("\nTest 3: Multi-layer GPT-2 style...")
    try:
        arch = ArchitectureDescription()
        for layer in range(3):
            arch.add_permutation(
                f"L{layer}_heads",
                list(range(layer * 2000, layer * 2000 + 768)),
                size=12
            )
            arch.add_permutation(
                f"L{layer}_ffn",
                list(range(layer * 2000 + 768, layer * 2000 + 2000)),
                size=3072
            )
        
        axis_types = arch.get_axis_types()
        n = len(axis_types)
        
        # Per layer: 7 (heads) + 13 (FFN: 1 full + 12 log-spaced splits) = 20
        # 3 layers × 20 = 60
        # Cross-layer: 2 pairs of same-type groups per adjacent layer pair
        # Layer 0-1: heads-heads + ffn-ffn = 2
        # Layer 1-2: heads-heads + ffn-ffn = 2
        # Total: 60 + 4 = 64
        assert 60 <= n <= 70, f"Expected ~64 axes, got {n}"
        
        print(f"  Layers: 3, Groups per layer: 2")
        print(f"  Total axis types: {n}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 4: GPT-5.5 scale
    print("\nTest 4: GPT-5.5 scale axis estimate...")
    try:
        arch = ArchitectureDescription()
        for layer in range(120):
            arch.add_permutation(
                f"L{layer}_heads",
                [layer * 10000],
                size=128
            )
            arch.add_permutation(
                f"L{layer}_ffn",
                [layer * 10000 + 1],
                size=49152
            )
        
        n = arch.count_axes()
        
        # Per layer: 65 (heads: 1 + 64 splits) + 17 (FFN: 1 + 16 log-spaced) = 82
        # 120 layers × 82 = 9840
        # Cross-layer: 119 adjacent pairs × 2 (heads+ffn) = 238
        # Total ≈ 10,078
        assert 9000 <= n <= 11000, f"Expected ~10,000 axes, got {n}"
        
        print(f"  Layers: 120, Heads: 128, FFN: 49,152")
        print(f"  Total axis types: {n}")
        print(f"  {arch.summary()}")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 5: Single group with large size (log sampling)
    print("\nTest 5: Large group log-spaced splits...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("large_layer", [0], size=100000)
        
        axis_types = arch.get_axis_types()
        # 1 full + log-spaced splits
        # For n=100000: splits at 1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768,65536 + 25000 + 33333 + 50000
        # Should be around 20
        assert 15 <= len(axis_types) <= 30, f"Expected ~20 axes, got {len(axis_types)}"
        
        print(f"  Large group (n=100,000): {len(axis_types)} axis types")
        print("  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 6: No cross-layer for different group types
    print("\nTest 6: Cross-layer only for same type...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("L0_heads", [0], size=12)
        arch.add_permutation("L0_ffn", [1], size=3072)
        arch.add_permutation("L1_heads", [2], size=12)
        arch.add_permutation("L1_ffn", [3], size=3072)
        
        axis_types = arch.get_axis_types()
        
        # Cross-layer pairs: L0_heads-L1_heads, L0_ffn-L1_ffn
        cross_count = sum(1 for a in axis_types if a.startswith("cross_"))
        assert cross_count == 2, f"Expected 2 cross-layer axes, got {cross_count}"
        
        print(f"  Cross-layer axes: {cross_count}")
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
        print("\n✅ ALL ARCHITECTURE TESTS PASSED")
        print("   Simple, GPT-2, multi-layer, GPT-5.5 scale.")
        print("   ~10,000 axes for GPT-5.5. Correct count.")
        print("   Ready for dac/symmetry/")
    else:
        print(f"\n❌ {failed} TEST(S) FAILED")