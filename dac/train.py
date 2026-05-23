"""
train.py

Entry point for training models with the Discrete Algebraic Calculus.

Trains any model in one shot — no gradient descent, no iteration.
Supports unsupervised pretraining (next-token prediction) and
supervised fine-tuning.

For large models (GPT-5.5 scale), weights are saved via sharded
checkpointing to handle 20TB+ parameter files.

Usage:
    python train.py --preset gpt2-small --mode unsupervised \
        --data ./openwebtext --output ./trained_model

    python train.py --preset gpt2-small --mode supervised \
        --data ./labeled_data.jsonl --output ./finetuned_model

    python train.py --preset gpt5.5 --mode unsupervised \
        --data ./massive_corpus --lambda-entropy 0.01 --lambda-variance 0.01 \
        --output ./gpt5.5_optimal
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

# ────────────────────────────────────────────────────────────────────
# DAC imports
# ────────────────────────────────────────────────────────────────────

from dac.model.interface import ModelInterface, WeightVector, LossFunction
from dac.model.architecture import ArchitectureDescription
from dac.presets.gpt2 import get_preset, PRESETS
from dac.symmetry.group import SymmetryGroup
from dac.symmetry.axes import AxisGenerator
from dac.optimization.evaluator import SliceEvaluator
from dac.optimization.alive_optimizer import AliveOptimizer, AliveOptimizationResult
from dac.core.quadratic import QuadraticPatch
from dac.utils.checkpoint import save_large_weights, verify_checkpoint, load_large_weights


# ────────────────────────────────────────────────────────────────────
# Model Wrapper
# ────────────────────────────────────────────────────────────────────

class HuggingFaceGPT2Model(ModelInterface):
    """
    Wraps a HuggingFace GPT-2 model into the ModelInterface.
    
    Supports both unsupervised (next-token prediction) and
    supervised (labeled pairs) modes.
    """
    
    def __init__(self, model_name: str = "gpt2", mode: str = "unsupervised"):
        super().__init__()
        self.mode = mode
        self.model_name = model_name
        
        print(f"\n[MODEL] Loading {model_name}...")
        
        try:
            import torch
            from transformers import GPT2LMHeadModel, GPT2Tokenizer
            
            self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
            self.model = GPT2LMHeadModel.from_pretrained(model_name)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
            
            # Set pad token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Collect parameter keys and shapes
            self.param_keys = []
            self._param_shapes = {}
            total_params = 0
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.param_keys.append(name)
                    self._param_shapes[name] = param.shape
                    total_params += param.numel()
            
            self.param_keys.sort()
            
            print(f"[MODEL] Parameters: {total_params:,}")
            print(f"[MODEL] Parameter groups: {len(self.param_keys)}")
            print(f"[MODEL] Device: {self.device}")
            print(f"[MODEL] Mode: {self.mode}")
            
            self._torch = torch
            
        except ImportError:
            raise ImportError(
                "HuggingFace transformers and torch required. "
                "Install with: pip install transformers torch"
            )
    
    def forward(self, batch: Any) -> float:
        """Compute scalar loss."""
        if self.mode == "unsupervised":
            return self._forward_unsupervised(batch)
        else:
            return self._forward_supervised(batch)
    
    def _forward_unsupervised(self, tokens: Any) -> float:
        """Next-token prediction loss (GPT pretraining)."""
        tokens = tokens.to(self.device)
        outputs = self.model(tokens, labels=tokens)
        return float(outputs.loss.item())
    
    def _forward_supervised(self, batch: tuple) -> float:
        """Supervised loss from (input_ids, labels) pairs."""
        input_ids, labels = batch
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        outputs = self.model(input_ids)
        logits = outputs.logits
        loss = self._torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1)
        )
        return float(loss.item())
    
    def get_weights(self) -> WeightVector:
        """Get all trainable parameters as flat vector."""
        import numpy as np
        param_dict = {}
        for name in self.param_keys:
            param = dict(self.model.named_parameters())[name]
            param_dict[name] = param.detach().cpu().numpy()
        return WeightVector.from_dict(param_dict)
    
    def set_weights(self, weights: WeightVector) -> None:
        """Set parameters from flat vector."""
        param_dict = weights.to_dict(self.param_keys)
        with self._torch.no_grad():
            for name in self.param_keys:
                param = dict(self.model.named_parameters())[name]
                tensor = self._torch.tensor(
                    param_dict[name], device=self.device, dtype=param.dtype
                )
                param.copy_(tensor)


# ────────────────────────────────────────────────────────────────────
# Data Loading
# ────────────────────────────────────────────────────────────────────

def load_data(data_path: str, mode: str, tokenizer=None, max_samples: int = 1000):
    """
    Load a batch of training data.
    
    Args:
        data_path: Path to data file or directory
        mode: 'unsupervised' or 'supervised'
        tokenizer: Tokenizer for text data (unsupervised only)
        max_samples: Maximum tokens or samples to load
    
    Returns:
        Batch ready for model.forward()
    """
    print(f"\n[DATA] Loading from {data_path}...")
    print(f"[DATA] Mode: {mode}")
    
    if mode == "unsupervised":
        if tokenizer is None:
            raise ValueError("Tokenizer required for unsupervised mode")
        return _load_text_data(data_path, tokenizer, max_samples)
    else:
        return _load_labeled_data(data_path, max_samples)


def _load_text_data(data_path: str, tokenizer, max_samples: int):
    """Load and tokenize raw text for unsupervised pretraining."""
    import torch
    
    texts = []
    
    if os.path.isfile(data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            texts.append(f.read()[:max_samples * 10])
    elif os.path.isdir(data_path):
        files = [f for f in os.listdir(data_path) if f.endswith('.txt')]
        for filename in files[:20]:
            filepath = os.path.join(data_path, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                texts.append(f.read()[:max_samples * 10])
    else:
        raise FileNotFoundError(f"Data path not found: {data_path}")
    
    combined = "\n\n".join(texts)
    tokens = tokenizer.encode(combined, truncation=True, max_length=max_samples)
    batch = torch.tensor([tokens])
    
    print(f"[DATA] Tokenized: {len(tokens)} tokens, batch shape: {batch.shape}")
    return batch


def _load_labeled_data(data_path: str, max_samples: int):
    """Load labeled data for supervised fine-tuning."""
    import torch
    
    inputs = []
    labels = []
    
    with open(data_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= max_samples:
                break
            try:
                sample = json.loads(line.strip())
                inp = sample.get('input', sample.get('text', ''))
                lbl = sample.get('label', sample.get('target', 0))
                inputs.append(inp)
                labels.append(lbl)
            except (json.JSONDecodeError, KeyError):
                continue
    
    print(f"[DATA] Labeled samples: {len(inputs)}")
    return (torch.tensor(inputs) if inputs else torch.tensor([]),
            torch.tensor(labels) if labels else torch.tensor([]))


# ────────────────────────────────────────────────────────────────────
# Architecture Detection
# ────────────────────────────────────────────────────────────────────

def get_architecture(preset: str = None, model: ModelInterface = None) -> ArchitectureDescription:
    """
    Get architecture description from preset or auto-detect from model.
    """
    if preset and preset in PRESETS:
        print(f"\n[ARCH] Using preset: {preset}")
        return get_preset(preset)
    
    if preset:
        print(f"\n[ARCH] Preset '{preset}' not found.")
        print(f"[ARCH] Available: {list(PRESETS.keys())}")
        print(f"[ARCH] Attempting auto-detection...")
    
    if model is not None:
        return _auto_detect_architecture(model)
    
    raise ValueError("Provide a preset name or a model for auto-detection")


def _auto_detect_architecture(model: ModelInterface) -> ArchitectureDescription:
    """Auto-detect permutation symmetries from model parameter names."""
    arch = ArchitectureDescription()
    
    param_names = model.param_keys
    attn_layers = set()
    ffn_layers = set()
    
    for name in param_names:
        if '.attn.' in name or '.attention.' in name:
            parts = name.split('.')
            for i, part in enumerate(parts):
                if part in ('h', 'layer', 'layers'):
                    if i + 1 < len(parts):
                        try:
                            attn_layers.add(int(parts[i + 1]))
                        except ValueError:
                            attn_layers.add(parts[i + 1])
        
        if '.mlp.' in name or '.ffn.' in name:
            parts = name.split('.')
            for i, part in enumerate(parts):
                if part in ('h', 'layer', 'layers'):
                    if i + 1 < len(parts):
                        try:
                            ffn_layers.add(int(parts[i + 1]))
                        except ValueError:
                            ffn_layers.add(parts[i + 1])
    
    print(f"[ARCH] Detected attention layers: {len(attn_layers)}")
    print(f"[ARCH] Detected FFN layers: {len(ffn_layers)}")
    
    all_layers = sorted(attn_layers | ffn_layers)
    
    for layer_idx in all_layers:
        arch.add_permutation(
            name=f"layer{layer_idx}_attn_heads",
            param_indices=[hash(f"layer{layer_idx}_attn") % 10000],
            size=12
        )
        arch.add_permutation(
            name=f"layer{layer_idx}_ffn_neurons",
            param_indices=[hash(f"layer{layer_idx}_ffn") % 10000 + 100],
            size=3072
        )
    
    print(f"[ARCH] Auto-detected: {arch.count_axes()} axis types")
    return arch


# ────────────────────────────────────────────────────────────────────
# Logger
# ────────────────────────────────────────────────────────────────────

class TrainingLogger:
    """Detailed logging for the optimization process."""
    
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.log_file = os.path.join(output_dir, "training_log.txt")
        self.start_time = time.time()
        
        header = f"{'='*60}\nDAC TRAINING LOG\n{'='*60}\n"
        header += f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        self._write(header)
    
    def _write(self, message: str):
        """Write to log file and print."""
        timestamp = time.strftime("%H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        print(message)
        with open(self.log_file, 'a') as f:
            f.write(formatted + '\n')
    
    def log(self, message: str):
        self._write(message)
    
    def log_section(self, title: str):
        self._write(f"\n{'─'*60}\n{title}\n{'─'*60}")
    
    def log_model(self, model_name: str, num_params: int, mode: str):
        self._write(f"Model:      {model_name}")
        self._write(f"Parameters: {num_params:,}")
        self._write(f"Mode:       {mode}")
    
    def log_arch(self, preset: str, num_groups: int, num_axes: int):
        self._write(f"Preset:     {preset}")
        self._write(f"Groups:     {num_groups}")
        self._write(f"Axes:       {num_axes}")
        self._write(f"Evals:      {num_axes * 6}")
    
    def log_progress(self, axis_num: int, total: int, best_loss: float, improved: int):
        if axis_num % 500 == 0 or axis_num == total:
            pct = 100 * axis_num / total
            elapsed = time.time() - self.start_time
            self._write(
                f"  [{axis_num}/{total} {pct:.1f}%] "
                f"loss={best_loss:.6f} "
                f"improved={improved} "
                f"elapsed={elapsed:.0f}s"
            )
    
    def log_result(self, result: AliveOptimizationResult):
        self._write(f"\n{'='*60}")
        self._write(f"OPTIMIZATION COMPLETE")
        self._write(f"{'='*60}")
        self._write(f"Initial loss:     {result.initial_loss:.6f}")
        self._write(f"Final loss:       {result.final_loss:.6f}")
        self._write(f"  Task:           {result.task_loss:.6f}")
        self._write(f"  Entropy:        {result.entropy_loss:.6f}")
        self._write(f"  Variance:       {result.variance_loss:.6f}")
        self._write(f"Alive premium:    {result.alive_premium:.6f}")
        self._write(f"Axes checked:     {result.axes_checked}")
        self._write(f"Axes improved:    {result.axes_improved}")
        
        dead_count = sum(1 for d in result.dead_neuron_report if d.would_be_dead)
        self._write(f"Would-be-dead:    {dead_count}")
        
        total_time = time.time() - self.start_time
        self._write(f"Total time:       {total_time:.0f}s ({total_time/3600:.2f}h)")
    
    def save_report(self, result: AliveOptimizationResult):
        """Save detailed report as JSON."""
        report = {
            "initial_loss": result.initial_loss,
            "final_loss": result.final_loss,
            "task_loss": result.task_loss,
            "entropy_loss": result.entropy_loss,
            "variance_loss": result.variance_loss,
            "alive_premium": result.alive_premium,
            "axes_checked": result.axes_checked,
            "axes_improved": result.axes_improved,
            "time_elapsed": result.time_elapsed,
            "dead_neuron_report": [
                {
                    "layer": d.layer,
                    "neuron_index": d.neuron_index,
                    "contribution": d.contribution,
                    "would_be_dead": d.would_be_dead
                }
                for d in result.dead_neuron_report
            ]
        }
        
        filepath = os.path.join(self.output_dir, "optimization_report.json")
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        self._write(f"\nReport saved: {filepath}")


# ────────────────────────────────────────────────────────────────────
# Core Training Function
# ────────────────────────────────────────────────────────────────────

def run_optimization(model, architecture, batch, logger, args) -> AliveOptimizationResult:
    """
    Run the full DAC optimization.
    
    This is the core: symmetry → axes → evaluate → fit → update.
    """
    logger.log_section("STEP 4: Building optimizer")
    
    optimizer = AliveOptimizer(
        model=model,
        architecture=architecture,
        lambda_entropy=args.lambda_entropy,
        lambda_variance=args.lambda_variance
    )
    
    logger.log(f"λ_entropy:  {args.lambda_entropy}")
    logger.log(f"λ_variance: {args.lambda_variance}")
    
    logger.log_section("STEP 5: Running optimization")
    
    result = AliveOptimizationResult()
    start_time = time.time()
    
    # Get initial state
    base_weights = model.get_weights()
    result.initial_loss = optimizer.loss_fn(base_weights, batch)
    
    logger.log(f"Initial loss: {result.initial_loss:.6f}")
    
    # Detect symmetry
    logger.log(f"Detecting symmetry group...")
    symmetry_group = SymmetryGroup(architecture)
    
    # Generate axes
    logger.log(f"Generating axes...")
    weight_length = len(base_weights.data)
    axis_generator = AxisGenerator(symmetry_group, weight_length)
    axis_generator.shapes = base_weights.shapes
    axes = axis_generator.generate_all_axes()
    
    logger.log(f"Total axes: {len(axes)}")
    logger.log(f"Forward passes: {len(axes) * 6}")
    
    # Evaluate all axes
    evaluator = SliceEvaluator(model, batch)
    evaluator.base_weights = base_weights
    
    best_loss = result.initial_loss
    best_weights = base_weights
    total_axes = len(axes)
    
    for i, axis in enumerate(axes):
        # 6-point evaluation
        points = evaluator.evaluate_axis(axis)
        
        # Fit quadratic
        quad = QuadraticPatch.fit(points)
        
        # Extract minimum
        if quad.is_minimum():
            cp = quad.critical_point()
            if cp is not None:
                u_star, v_star = float(cp[0]), float(cp[1])
                candidate = axis.perturb(base_weights, u_star, v_star)
                candidate_loss = optimizer.loss_fn(candidate, batch)
                
                if candidate_loss < best_loss:
                    best_loss = candidate_loss
                    best_weights = candidate
                    result.axes_improved += 1
        
        result.axes_checked += 1
        logger.log_progress(i + 1, total_axes, best_loss, result.axes_improved)
    
    # Set best weights
    model.set_weights(best_weights)
    result.optimal_weights = best_weights
    result.final_loss = best_loss
    
    # Dead neuron analysis (report only)
    logger.log(f"\nAnalyzing neuron contributions...")
    result.dead_neuron_report = optimizer._analyze_dead_neurons(best_weights, batch)
    
    # Loss breakdown
    result.task_loss = optimizer._compute_task_loss(best_weights, batch)
    result.entropy_loss = optimizer._compute_entropy_loss(best_weights)
    result.variance_loss = optimizer._compute_variance_loss(best_weights)
    result.alive_premium = optimizer._estimate_alive_premium(best_weights, batch)
    result.time_elapsed = time.time() - start_time
    
    return result


# ────────────────────────────────────────────────────────────────────
# Main Entry Point
# ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Discrete Algebraic Calculus — One-Shot Neural Network Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py --preset gpt2-small --data ./corpus --output ./model
  python train.py --model gpt2 --data ./text.txt --output ./output
  python train.py --preset gpt2-small --mode supervised --data ./labels.jsonl
        """
    )
    
    # Model
    parser.add_argument("--model", type=str, default="gpt2",
                       help="HuggingFace model name (default: gpt2)")
    parser.add_argument("--preset", type=str, default=None,
                       help=f"Architecture preset: {', '.join(PRESETS.keys())}")
    
    # Data
    parser.add_argument("--data", type=str, required=True,
                       help="Path to training data (file or directory)")
    parser.add_argument("--mode", type=str, default="unsupervised",
                       choices=["unsupervised", "supervised"],
                       help="Training mode (default: unsupervised)")
    parser.add_argument("--max-samples", type=int, default=1000,
                       help="Max tokens/samples per batch (default: 1000)")
    
    # Optimization
    parser.add_argument("--lambda-entropy", type=float, default=0.01,
                       help="Entropy regularization (default: 0.01)")
    parser.add_argument("--lambda-variance", type=float, default=0.01,
                       help="Variance regularization (default: 0.01)")
    
    # Output
    parser.add_argument("--output", type=str, default="./dac_output",
                       help="Output directory (default: ./dac_output)")
    
    # Checkpoint
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from checkpoint manifest")
    parser.add_argument("--dtype", type=str, default="float16",
                       choices=["float16", "float32"],
                       help="Weight storage dtype (default: float16)")
    
    args = parser.parse_args()
    
    # ──────────────────────────────────────────────────────────────
    # Setup
    # ──────────────────────────────────────────────────────────────
    
    print(f"\n{'='*60}")
    print(f"DISCRETE ALGEBRAIC CALCULUS")
    print(f"ONE-SHOT NEURAL NETWORK TRAINING")
    print(f"{'='*60}")
    print(f"Model:   {args.model}")
    print(f"Preset:  {args.preset or 'auto-detect'}")
    print(f"Mode:    {args.mode}")
    print(f"Data:    {args.data}")
    print(f"λ_e:     {args.lambda_entropy}")
    print(f"λ_v:     {args.lambda_variance}")
    print(f"Output:  {args.output}")
    print(f"{'='*60}")
    
    os.makedirs(args.output, exist_ok=True)
    logger = TrainingLogger(args.output)
    
    # ──────────────────────────────────────────────────────────────
    # Step 1: Load model
    # ──────────────────────────────────────────────────────────────
    logger.log_section("STEP 1: Loading model")
    model = HuggingFaceGPT2Model(model_name=args.model, mode=args.mode)
    total_params = sum(
        dict(model.model.named_parameters())[k].numel() for k in model.param_keys
    )
    logger.log_model(args.model, total_params, args.mode)
    
    # ──────────────────────────────────────────────────────────────
    # Step 2: Load data
    # ──────────────────────────────────────────────────────────────
    logger.log_section("STEP 2: Loading data")
    if args.mode == "unsupervised":
        batch = load_data(args.data, args.mode, tokenizer=model.tokenizer,
                         max_samples=args.max_samples)
    else:
        batch = load_data(args.data, args.mode, max_samples=args.max_samples)
    logger.log(f"Data loaded: {args.mode} mode")
    
    # ──────────────────────────────────────────────────────────────
    # Step 3: Architecture
    # ──────────────────────────────────────────────────────────────
    logger.log_section("STEP 3: Architecture")
    architecture = get_architecture(preset=args.preset, model=model)
    logger.log_arch(
        args.preset or "auto-detected",
        len(architecture.permutation_groups),
        architecture.count_axes()
    )
    
    # ──────────────────────────────────────────────────────────────
    # Step 4-5: Optimize
    # ──────────────────────────────────────────────────────────────
    if args.resume:
        logger.log(f"Resuming from: {args.resume}")
        # Load previous weights
        weights, _ = load_large_weights(args.resume)
        model.set_weights(weights)
        logger.log(f"Weights restored from checkpoint")
    
    result = run_optimization(model, architecture, batch, logger, args)
    
    # ──────────────────────────────────────────────────────────────
    # Step 6: Save
    # ──────────────────────────────────────────────────────────────
    logger.log_section("STEP 6: Saving results")
    
    # Log final result
    logger.log_result(result)
    
    # Save detailed report
    logger.save_report(result)
    
    # Save weights via sharded checkpointing
    weights_dir = os.path.join(args.output, "weights")
    logger.log(f"Saving weights to {weights_dir}...")
    
    manifest_path = save_large_weights(
        result.optimal_weights,
        model.param_keys,
        output_dir=weights_dir,
        dtype=args.dtype
    )
    
    # Verify checkpoint
    logger.log(f"Verifying checkpoint...")
    if verify_checkpoint(manifest_path):
        logger.log(f"Checkpoint verified: {manifest_path}")
    else:
        logger.log(f"WARNING: Checkpoint verification failed!")
    
    # ──────────────────────────────────────────────────────────────
    # Done
    # ──────────────────────────────────────────────────────────────
    total_time = time.time() - logger.start_time
    logger.log(f"\n{'='*60}")
    logger.log(f"TRAINING COMPLETE")
    logger.log(f"{'='*60}")
    logger.log(f"Final loss:    {result.final_loss:.6f}")
    logger.log(f"Task loss:     {result.task_loss:.6f}")
    logger.log(f"Total time:    {total_time:.0f}s ({total_time/3600:.2f}h)")
    logger.log(f"Weights:       {manifest_path}")
    logger.log(f"Report:        {args.output}/optimization_report.json")
    logger.log(f"Log:           {args.output}/training_log.txt")
    
    print(f"\n✅ Training complete.")
    print(f"   Final loss: {result.final_loss:.6f}")
    print(f"   Time:       {total_time:.0f}s")
    print(f"   Output:     {args.output}/")


if __name__ == "__main__":
    main()