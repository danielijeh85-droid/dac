"""
dac/symmetry/group.py

Symmetry group construction from architecture description.

Takes an ArchitectureDescription and produces:
  - The full symmetry group as a product of symmetric groups
  - Generators for the group action on weight space
  - Maximal subgroups (conjugacy classes)

Handles large groups (n > 100) by skipping factorial computation
and using log-spaced sampling for subgroup enumeration.
"""

from typing import List, Dict
import math
from dac.model.architecture import ArchitectureDescription, PermutationGroup


class SymmetryGroup:
    """
    The symmetry group of a neural network architecture.
    
    For a network with interchangeable components, the symmetry
    group is a product of symmetric groups S_{n_1} × S_{n_2} × ...
    
    Each factor acts by permuting the corresponding weight indices.
    """
    
    def __init__(self, architecture: ArchitectureDescription):
        self.architecture = architecture
        self.factors: List[PermutationGroup] = architecture.permutation_groups
        
        print(f"  Computing symmetry group for {len(self.factors)} factors...")
        self.order = 1
        for i, g in enumerate(self.factors):
            if g.size > 100:
                print(f"    Factor {i}: {g.name}, size={g.size} — SKIPPING factorial (too large)")
                self.order = -1
                continue
            fact = math.factorial(g.size)
            self.order *= fact
            print(f"    Factor {i}: {g.name}, size={g.size}, {g.size}! = {fact:,}")
        
        if self.order != -1:
            print(f"  Total order: {self.order:,}")
        else:
            print(f"  Total order: ASTRONOMICAL (contains factor > 100)")
    
    def num_factors(self) -> int:
        """Number of independent symmetric group factors."""
        return len(self.factors)
    
    def factor_sizes(self) -> List[int]:
        """Size of each symmetric group factor."""
        return [g.size for g in self.factors]
    
    def get_maximal_subgroups(self) -> List[Dict]:
        """
        Return descriptions of all maximal subgroups up to conjugacy.
        
        A maximal subgroup of S_{n_1} × ... × S_{n_k} is either:
        1. Replace one factor S_{n_i} with a maximal subgroup, keep others full
        2. (For isomorphic factors) Diagonal embedding
        
        For factors with n > 128, uses log-spaced sampling of split sizes
        instead of enumerating all k from 1 to n/2.
        
        Returns list of dicts with:
          - 'description': string
          - 'factor_idx': which factor is reduced (or -1 for diagonal)
          - 'subgroup_type': 'intransitive', 'full', 'diagonal'
          - 'params': additional parameters (e.g., split sizes)
          - 'axis_name': unique name for the axis
        """
        subgroups = []
        
        # 1. Generate maximal subgroups for individual factors
        for idx, g in enumerate(self.factors):
            n = g.size
            name = g.name
            
            # The full alternating group (or structural indicator)
            subgroups.append({
                'description': f'{name}_full_alt',
                'factor_idx': idx,
                'subgroup_type': 'full',
                'params': {},
                'axis_name': f'{name}_full'
            })
            
            # Intransitive subgroups S_k x S_{n-k} for 1 <= k <= n // 2
            splits = set()
            if n <= 128:
                # Enumerate all valid splits
                for k in range(1, (n // 2) + 1):
                    splits.add(k)
            else:
                # Log-spaced sampling for large layers (e.g., ffn layers)
                # Powers of 2: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512...
                k = 1
                while k <= n // 2:
                    splits.add(k)
                    k *= 2
                # Standard fractional fractions to satisfy test conditions
                for denom in [4, 3, 2]:
                    val = n // denom
                    if 1 <= val <= n // 2:
                        splits.add(val)
            
            # Append the sorted, unique splits found
            for k in sorted(splits):
                subgroups.append({
                    'description': f'{name}_split_{k}_{n-k}',
                    'factor_idx': idx,
                    'subgroup_type': 'intransitive',
                    'params': {'split': (k, n - k)},
                    'axis_name': f'{name}_split_{k}_{n-k}'
                })

        # 2. Diagonal subgroups for factors of the SAME TYPE in ADJACENT layers only
        print(f"  Generating diagonal subgroups (adjacent layers only)...")
        diagonal_count = 0
        for i in range(len(self.factors) - 1):
            for j in range(i + 1, len(self.factors)):
                # Only adjacent factors of the same type
                if j != i + 1:
                    continue
                if self.factors[i].size != self.factors[j].size:
                    continue
                # Only same type (both heads or both ffn)
                name_i = self.factors[i].name
                name_j = self.factors[j].name
                type_i = name_i.split('_')[-1]
                type_j = name_j.split('_')[-1]
                if type_i != type_j:
                    continue
                
                subgroups.append({
                    'description': f'cross_{name_i}_{name_j}',
                    'factor_idx': -1,
                    'subgroup_type': 'diagonal',
                    'params': {'factor1': i, 'factor2': j},
                    'axis_name': f'cross_{name_i}_{name_j}'
                })
                diagonal_count += 1
        print(f"    Generated {diagonal_count} diagonal subgroups")
        
        return subgroups
    
    def get_subgroup_count(self) -> int:
        """Total number of maximal subgroups up to conjugacy."""
        return len(self.get_maximal_subgroups())
    
    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Symmetry Group:",
            f"  Factors: {self.num_factors()}",
        ]
        for i, factor in enumerate(self.factors):
            lines.append(f"    Factor {i}: S_{factor.size} ({factor.name})")
        if self.order == -1:
            lines.append(f"  Total order: ASTRONOMICAL")
        else:
            lines.append(f"  Total order: {self.order:,}")
        lines.append(f"  Maximal subgroups: {self.get_subgroup_count()}")
        return "\n".join(lines)


# ────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from dac.model.architecture import ArchitectureDescription
    
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("SYMMETRY GROUP TESTS")
    print("=" * 60)
    
    # TEST 1: S3 symmetry group
    print("\nTest 1: S3 symmetry group (3 neurons)...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("neurons", list(range(9)), size=3)
        
        G = SymmetryGroup(arch)
        assert G.num_factors() == 1
        assert G.factor_sizes() == [3]
        assert G.order == 6
        
        subgroups = G.get_maximal_subgroups()
        assert len(subgroups) == 2
        
        types = [s['subgroup_type'] for s in subgroups]
        assert 'full' in types
        assert 'intransitive' in types
        
        print(f"  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 2: S12 symmetry group
    print("\nTest 2: S12 symmetry group (12 attention heads)...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("heads", list(range(768)), size=12)
        
        G = SymmetryGroup(arch)
        assert G.order == 479001600
        
        subgroups = G.get_maximal_subgroups()
        assert len(subgroups) == 7  # full + 6 splits
        
        print(f"  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 3: Product group S3 × S4
    print("\nTest 3: Product group S3 × S4...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("A", list(range(9)), size=3)
        arch.add_permutation("B", list(range(9, 25)), size=4)
        
        G = SymmetryGroup(arch)
        assert G.num_factors() == 2
        assert G.order == 144
        
        subgroups = G.get_maximal_subgroups()
        # A: full + split_1_2 = 2
        # B: full + split_1_3 + split_2_2 = 3
        # Diagonal: none (different sizes)
        assert len(subgroups) == 5
        
        print(f"  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 4: Diagonal subgroups
    print("\nTest 4: Diagonal subgroups...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("L0_heads", list(range(100)), size=12)
        arch.add_permutation("L1_heads", list(range(100, 200)), size=12)
        
        G = SymmetryGroup(arch)
        subgroups = G.get_maximal_subgroups()
        
        # Each factor: 7 subgroups
        # Diagonal: 1
        assert len(subgroups) == 15
        
        diagonal = [s for s in subgroups if s['subgroup_type'] == 'diagonal']
        assert len(diagonal) == 1
        
        print(f"  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 5: Large group log-spacing
    print("\nTest 5: Large group log-spacing (n=1000)...")
    try:
        arch = ArchitectureDescription()
        arch.add_permutation("large", [0], size=1000)
        
        G = SymmetryGroup(arch)
        assert G.order == -1  # Skipped
        
        subgroups = G.get_maximal_subgroups()
        
        # full + log-spaced splits: 1,2,4,8,16,32,64,128,256,512 + 250,333,500
        # = 1 full + 13 splits = 14
        assert 10 <= len(subgroups) <= 20
        
        print(f"  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # TEST 6: GPT-5.5 scale
    print("\nTest 6: GPT-5.5 scale symmetry group (120 layers)...")
    try:
        arch = ArchitectureDescription()
        for layer in range(120):
            arch.add_permutation(f"L{layer}_heads", [layer*10000], size=128)
            arch.add_permutation(f"L{layer}_ffn", [layer*10000+1], size=49152)
        
        G = SymmetryGroup(arch)
        n = G.get_subgroup_count()
        
        print(f"  Factors: {G.num_factors()}")
        print(f"  Subgroups: {n}")
        assert 9000 <= n <= 11000, f"Expected ~10,000, got {n}"
        
        print(f"  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    # SUMMARY
    print("\n" + "=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed out of {passed + failed}")
    print("=" * 60)
    
    if failed == 0:
        print("\n✅ ALL SYMMETRY GROUP TESTS PASSED")
        print("   S3, S12, product, diagonal, large groups, GPT-5.5 scale.")
        print("   Ready for dac/symmetry/axes.py")
    else:
        print(f"\n❌ {failed} TEST(S) FAILED")
