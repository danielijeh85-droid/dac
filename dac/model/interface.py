"""
dac/model/interface.py

Universal model interface for the Discrete Algebraic Calculus.

Any model that provides:
  1. forward(batch) -> scalar loss
  2. get_weights() -> WeightVector
  3. set_weights(WeightVector) -> None

can be optimized by the calculus. No gradients. No backward pass.
"""

from typing import Any, Dict, List, Tuple
import numpy as np


class WeightVector:
    """Flat vector of all model parameters with shape tracking."""
    
    def __init__(self, data: np.ndarray, shapes: List[Tuple[int, ...]]):
        self.data = data
        self.shapes = shapes
    
    @classmethod
    def from_dict(cls, param_dict: Dict[str, np.ndarray]) -> 'WeightVector':
        shapes = []
        arrays = []
        for key in sorted(param_dict.keys()):
            arr = param_dict[key].flatten()
            shapes.append(param_dict[key].shape)
            arrays.append(arr)
        data = np.concatenate(arrays) if arrays else np.array([])
        return cls(data, shapes)
    
    def to_dict(self, keys: List[str]) -> Dict[str, np.ndarray]:
        result = {}
        idx = 0
        for key, shape in zip(sorted(keys), self.shapes):
            size = int(np.prod(shape))
            result[key] = self.data[idx:idx + size].reshape(shape)
            idx += size
        return result
    
    def __add__(self, other: 'WeightVector') -> 'WeightVector':
        return WeightVector(self.data + other.data, self.shapes)
    
    def __sub__(self, other: 'WeightVector') -> 'WeightVector':
        return WeightVector(self.data - other.data, self.shapes)
    
    def __mul__(self, scalar: float) -> 'WeightVector':
        return WeightVector(self.data * scalar, self.shapes)
    
    __rmul__ = __mul__
    
    def dot(self, other: 'WeightVector') -> float:
        return float(np.dot(self.data, other.data))
    
    def norm(self) -> float:
        return float(np.linalg.norm(self.data))
    
    def normalize(self) -> 'WeightVector':
        n = self.norm()
        return self if n == 0 else WeightVector(self.data / n, self.shapes)
    
    def copy(self) -> 'WeightVector':
        return WeightVector(self.data.copy(), [s for s in self.shapes])
    
    def __len__(self) -> int:
        return len(self.data)


class ModelInterface:
    """Universal interface for any model."""
    
    def __init__(self):
        self.param_keys: List[str] = []
    
    def forward(self, batch: Any) -> float:
        raise NotImplementedError
    
    def get_weights(self) -> WeightVector:
        raise NotImplementedError
    
    def set_weights(self, weights: WeightVector) -> None:
        raise NotImplementedError
    
    def evaluate_at(self, base: WeightVector,
                    d1: WeightVector, d2: WeightVector,
                    u: float, v: float, batch: Any) -> float:
        """Evaluate loss at base + u*d1 + v*d2."""
        perturbed = base + u * d1 + v * d2
        self.set_weights(perturbed)
        return self.forward(batch)


class LossFunction:
    """Wraps ModelInterface with optional alive-weight regularization."""
    
    def __init__(self, model: ModelInterface,
                 lambda_entropy: float = 0.0,
                 lambda_variance: float = 0.0):
        self.model = model
        self.lambda_entropy = lambda_entropy
        self.lambda_variance = lambda_variance
    
    def __call__(self, weights: WeightVector, batch: Any = None) -> float:
        self.model.set_weights(weights)
        loss = self.model.forward(batch) if batch is not None else 0.0
        
        if self.lambda_entropy > 0:
            w = np.abs(weights.data)
            s = w.sum()
            if s > 0:
                p = w / s
                eps = 1e-12
                entropy = -np.sum(p * np.log(p + eps))
                max_entropy = np.log(len(w))
                loss += self.lambda_entropy * (max_entropy - entropy)
        
        if self.lambda_variance > 0 and len(weights.shapes) > 0:
            shape = weights.shapes[0]
            if len(shape) >= 2:
                size = int(np.prod(shape))
                w_reshaped = weights.data[:size].reshape(shape[0], -1)
                neuron_vars = np.var(w_reshaped, axis=1)
                loss -= self.lambda_variance * np.mean(neuron_vars)
        
        return loss