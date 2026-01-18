"""
Configuration management for LLM experiments
"""

from dataclasses import dataclass, asdict
from typing import Optional
import json
import yaml
from pathlib import Path


@dataclass
class Config:
    """
    Central configuration for LLM experiments.
    Can be loaded from JSON/YAML or set programmatically.
    """
    # Model config
    model_name: str = "gpt2"
    model_size: str = "base"  # tiny, base, medium, large
    vocab_size: int = 50257
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    
    # Training config
    learning_rate: float = 1e-4
    batch_size: int = 32
    num_epochs: int = 3
    max_steps: Optional[int] = None
    warmup_steps: int = 500
    weight_decay: float = 0.01
    
    # Data config
    seq_length: int = 512
    data_path: str = "./data"
    dataset_name: str = "wikitext"
    
    # Optimization config
    use_mixed_precision: bool = True
    use_gradient_checkpointing: bool = False
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Hardware config
    device: str = "cuda"
    distributed: bool = False
    num_gpus: int = 1
    
    # Logging config
    log_interval: int = 100
    eval_interval: int = 500
    save_interval: int = 1000
    log_dir: str = "./logs"
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self, path: str):
        """Save config to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def from_json(cls, path: str) -> 'Config':
        """Load config from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)
    
    def to_yaml(self, path: str):
        """Save config to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    @classmethod
    def from_yaml(cls, path: str) -> 'Config':
        """Load config from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)
    
    def __repr__(self) -> str:
        """Pretty print configuration."""
        lines = [f"Config("]
        for key, value in asdict(self).items():
            lines.append(f"  {key}={value},")
        lines.append(")")
        return "\n".join(lines)
