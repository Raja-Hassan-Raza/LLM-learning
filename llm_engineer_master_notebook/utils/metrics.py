"""
Metrics and evaluation utilities for LLM systems
"""

import numpy as np
import torch
from typing import Dict, List, Tuple
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class MetricsTracker:
    """
    Track training/eval metrics with running averages and history.
    Useful for monitoring LLM training and inference performance.
    """
    metrics: Dict[str, List[float]] = field(default_factory=dict)
    timestamps: List[datetime] = field(default_factory=list)
    
    def update(self, **kwargs):
        """Add new metric values."""
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append(value)
        self.timestamps.append(datetime.now())
    
    def get_average(self, key: str, last_n: int = None) -> float:
        """Get average of metric over all or last_n steps."""
        if key not in self.metrics or not self.metrics[key]:
            return 0.0
        
        values = self.metrics[key]
        if last_n:
            values = values[-last_n:]
        return np.mean(values)
    
    def get_summary(self) -> Dict[str, float]:
        """Get averaged metrics across all tracked values."""
        return {key: self.get_average(key) for key in self.metrics}
    
    def reset(self):
        """Clear all tracked metrics."""
        self.metrics.clear()
        self.timestamps.clear()


def calculate_perplexity(loss: float) -> float:
    """
    Calculate perplexity from cross-entropy loss.
    
    Perplexity = exp(loss)
    Lower perplexity = better model (less surprised by data)
    
    Args:
        loss: Cross-entropy loss value
    
    Returns:
        Perplexity score
    """
    return np.exp(loss)


def calculate_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate classification accuracy.
    
    Args:
        predictions: Model predictions (logits or probabilities)
        targets: Ground truth labels
    
    Returns:
        Accuracy as percentage (0-100)
    """
    preds = torch.argmax(predictions, dim=-1)
    correct = (preds == targets).float().mean()
    return (correct.item() * 100)


def calculate_token_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate token-level accuracy for language modeling.
    
    Args:
        logits: Model logits [batch_size, seq_len, vocab_size]
        targets: Ground truth tokens [batch_size, seq_len]
    
    Returns:
        Token accuracy as percentage
    """
    batch_size, seq_len, vocab_size = logits.shape
    preds = torch.argmax(logits, dim=-1)  # [batch_size, seq_len]
    
    # Mask padding tokens (-100 convention in transformers)
    mask = targets != -100
    correct = (preds == targets) * mask
    
    return (correct.sum().item() / mask.sum().item() * 100) if mask.sum() > 0 else 0.0


def calculate_f1_score(precision: float, recall: float) -> float:
    """
    Calculate F1 score from precision and recall.
    
    Args:
        precision: Precision value (0-1)
        recall: Recall value (0-1)
    
    Returns:
        F1 score (0-1)
    """
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def estimate_vram_usage(
    model_params: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    dtype: str = "float32"
) -> Dict[str, float]:
    """
    Estimate VRAM usage for LLM inference and training.
    
    Args:
        model_params: Number of model parameters
        batch_size: Batch size
        seq_len: Sequence length
        vocab_size: Vocabulary size
        dtype: Data type ("float32" = 4 bytes, "float16" = 2 bytes, "int8" = 1 byte)
    
    Returns:
        Dictionary with VRAM estimates in GB
    """
    bytes_per_param = {"float32": 4, "float16": 2, "int8": 1}[dtype]
    
    # Model weights
    model_weights_gb = (model_params * bytes_per_param) / (1024**3)
    
    # Optimizer states (Adam uses 2x model size)
    optimizer_states_gb = model_weights_gb * 2
    
    # Activations (forward pass)
    # Rough estimate: batch_size * seq_len * hidden_dim * num_layers * 2 (forward+backward)
    hidden_dim = int((model_params / 12) ** 0.5)  # Rough estimate for transformer
    activations_gb = (batch_size * seq_len * hidden_dim * bytes_per_param) / (1024**3)
    
    # Gradients (same as model size)
    gradients_gb = model_weights_gb
    
    return {
        "model_weights_gb": model_weights_gb,
        "optimizer_states_gb": optimizer_states_gb,
        "activations_gb": activations_gb,
        "gradients_gb": gradients_gb,
        "total_training_gb": model_weights_gb + optimizer_states_gb + activations_gb + gradients_gb,
        "inference_only_gb": model_weights_gb + activations_gb
    }
