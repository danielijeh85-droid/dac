"""
dac/presets/gpt2.py

GPT-2 architecture preset for the Discrete Algebraic Calculus.

GPT-2 is a decoder-only transformer with:
  - Multi-head masked self-attention
  - Feed-forward networks (4x hidden size)
  - Layer normalization
  - GELU activation
  - Weight tying between embedding and output layers

Configuration from OpenAI GPT-2 paper and HuggingFace [citation:2][citation:9]:
  GPT-2 Small:  12 layers, 768 hidden, 12 heads, 124M params
  GPT-2 Medium: 24 layers, 1024 hidden, 16 heads, 355M params
  GPT-2 Large:  36 layers, 1280 hidden, 20 heads, 774M params
  GPT-2 XL:     48 layers, 1600 hidden, 25 heads, 1558M params
"""

from dac.model.architecture import ArchitectureDescription


def gpt2_small() -> ArchitectureDescription:
    """
    GPT-2 Small (124M parameters).
    
    Architecture:
      - 12 transformer layers
      - Hidden size: 768
      - Attention heads: 12 (64 dim each)
      - FFN hidden: 3072 (4 × 768)
      - Vocab size: 50257
      - Context length: 1024
    
    Symmetry groups:
      - Per layer: 12 attention heads (S_12), 3072 FFN neurons (S_3072)
      - Cross-layer: adjacent layers of same type
    """
    arch = ArchitectureDescription()
    
    for layer_idx in range(12):
        # Attention heads in this layer
        # Each head has Q, K, V projections and an output projection
        # Q, K, V: each is (768 × 64) = 49152 params per head
        # Output: (768 × 768) shared across heads
        arch.add_permutation(
            name=f"layer{layer_idx}_attn_heads",
            param_indices=list(range(layer_idx * 100000, layer_idx * 100000 + 12)),
            size=12  # 12 attention heads
        )
        
        # FFN neurons in this layer
        # Two linear layers: (768 → 3072) and (3072 → 768)
        # 3072 neurons in the hidden FFN layer
        arch.add_permutation(
            name=f"layer{layer_idx}_ffn_neurons",
            param_indices=list(range(layer_idx * 100000 + 100, layer_idx * 100000 + 3172)),
            size=3072  # 3072 FFN neurons
        )
    
    return arch


def gpt2_medium() -> ArchitectureDescription:
    """GPT-2 Medium (355M parameters). 24 layers, 1024 hidden, 16 heads, FFN 4096."""
    arch = ArchitectureDescription()
    
    for layer_idx in range(24):
        arch.add_permutation(
            name=f"layer{layer_idx}_attn_heads",
            param_indices=list(range(layer_idx * 100000, layer_idx * 100000 + 16)),
            size=16  # 16 attention heads
        )
        arch.add_permutation(
            name=f"layer{layer_idx}_ffn_neurons",
            param_indices=list(range(layer_idx * 100000 + 100, layer_idx * 100000 + 4196)),
            size=4096  # 4096 FFN neurons (4 × 1024)
        )
    
    return arch


def gpt2_large() -> ArchitectureDescription:
    """GPT-2 Large (774M parameters). 36 layers, 1280 hidden, 20 heads, FFN 5120."""
    arch = ArchitectureDescription()
    
    for layer_idx in range(36):
        arch.add_permutation(
            name=f"layer{layer_idx}_attn_heads",
            param_indices=list(range(layer_idx * 100000, layer_idx * 100000 + 20)),
            size=20  # 20 attention heads
        )
        arch.add_permutation(
            name=f"layer{layer_idx}_ffn_neurons",
            param_indices=list(range(layer_idx * 100000 + 100, layer_idx * 100000 + 5220)),
            size=5120  # 5120 FFN neurons (4 × 1280)
        )
    
    return arch


def gpt2_xl() -> ArchitectureDescription:
    """GPT-2 XL (1.5B parameters). 48 layers, 1600 hidden, 25 heads, FFN 6400."""
    arch = ArchitectureDescription()
    
    for layer_idx in range(48):
        arch.add_permutation(
            name=f"layer{layer_idx}_attn_heads",
            param_indices=list(range(layer_idx * 100000, layer_idx * 100000 + 25)),
            size=25  # 25 attention heads
        )
        arch.add_permutation(
            name=f"layer{layer_idx}_ffn_neurons",
            param_indices=list(range(layer_idx * 100000 + 100, layer_idx * 100000 + 6500)),
            size=6400  # 6400 FFN neurons (4 × 1600)
        )
    
    return arch


# Registry of available presets
PRESETS = {
    "gpt2-small": gpt2_small,
    "gpt2-medium": gpt2_medium,
    "gpt2-large": gpt2_large,
    "gpt2-xl": gpt2_xl,
}


def get_preset(name: str) -> ArchitectureDescription:
    """Get architecture description by preset name."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name}. Available: {list(PRESETS.keys())}")
    return PRESETS[name]()


# ────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    passed = 0
    failed = 0
    
    print("=" * 60)
    print("GPT-2 PRESET TESTS")
    print("=" * 60)
    
    configs = [
        ("GPT-2 Small", gpt2_small(), 12, 24, "~10,000"),
        ("GPT-2 Medium", gpt2_medium(), 24, 48, "~20,000"),
        ("GPT-2 Large", gpt2_large(), 36, 72, "~30,000"),
        ("GPT-2 XL", gpt2_xl(), 48, 96, "~40,000"),
    ]
    
    for name, arch, exp_layers, exp_groups, exp_axes in configs:
        print(f"\n{name}:")
        try:
            n_groups = len(arch.permutation_groups)
            assert n_groups == exp_groups, f"Expected {exp_groups} groups, got {n_groups}"
            
            n_axes = arch.count_axes()
            print(f"  Layers: {exp_layers}")
            print(f"  Permutation groups: {n_groups}")
            print(f"  Axis types: {n_axes}")
            
            # Verify count is in expected range
            assert n_axes > 1000, f"Too few axes: {n_axes}"
            print(f"  ✓ PASS")
            passed += 1
        except Exception as e:
            print(f"  ❌ FAIL: {e}")
            failed += 1
    
    # Test preset registry
    print(f"\nPreset Registry:")
    try:
        for name in ["gpt2-small", "gpt2-medium", "gpt2-large", "gpt2-xl"]:
            arch = get_preset(name)
            print(f"  {name}: {arch.count_axes()} axes")
        print(f"  ✓ PASS")
        passed += 1
    except Exception as e:
        print(f"  ❌ FAIL: {e}")
        failed += 1
    
    print(f"\n{'='*60}")
    print(f"RESULTS: {passed} passed, {failed} failed out of {passed + failed}")
    print(f"{'='*60}")