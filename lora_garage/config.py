"""Training config manager: YAML templates, validation, presets."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Built-in QLoRA and full LoRA templates
# ---------------------------------------------------------------------------
TEMPLATES: dict[str, dict[str, Any]] = {
    "qlora-7b": {
        "method": "qlora",
        "description": "QLoRA config for 7B parameter models (e.g., Llama-2-7B, Mistral-7B)",
        "base_model": "meta-llama/Llama-2-7b-hf",
        "lora": {
            "r": 64,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"],
            "bias": "none",
            "task_type": "CAUSAL_LM",
        },
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
        },
        "training": {
            "num_train_epochs": 3,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 4,
            "learning_rate": 2.0e-4,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.03,
            "weight_decay": 0.001,
            "max_grad_norm": 0.3,
            "max_seq_length": 2048,
            "fp16": False,
            "bf16": True,
            "logging_steps": 10,
            "save_strategy": "epoch",
            "optim": "paged_adamw_32bit",
            "gradient_checkpointing": True,
        },
    },
    "qlora-13b": {
        "method": "qlora",
        "description": "QLoRA config for 13B parameter models",
        "base_model": "meta-llama/Llama-2-13b-hf",
        "lora": {
            "r": 64,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"],
            "bias": "none",
            "task_type": "CAUSAL_LM",
        },
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
        },
        "training": {
            "num_train_epochs": 2,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 8,
            "learning_rate": 1.0e-4,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.03,
            "weight_decay": 0.001,
            "max_grad_norm": 0.3,
            "max_seq_length": 2048,
            "fp16": False,
            "bf16": True,
            "logging_steps": 10,
            "save_strategy": "epoch",
            "optim": "paged_adamw_32bit",
            "gradient_checkpointing": True,
        },
    },
    "full-lora-7b": {
        "method": "lora",
        "description": "Full-precision LoRA for 7B models (requires more VRAM)",
        "base_model": "meta-llama/Llama-2-7b-hf",
        "lora": {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "bias": "none",
            "task_type": "CAUSAL_LM",
        },
        "quantization": None,
        "training": {
            "num_train_epochs": 3,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 4,
            "learning_rate": 3.0e-4,
            "lr_scheduler_type": "linear",
            "warmup_ratio": 0.06,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "max_seq_length": 2048,
            "fp16": True,
            "bf16": False,
            "logging_steps": 10,
            "save_strategy": "steps",
            "save_steps": 200,
            "optim": "adamw_torch",
            "gradient_checkpointing": False,
        },
    },
    "qlora-70b": {
        "method": "qlora",
        "description": "QLoRA config for 70B parameter models (minimal VRAM usage)",
        "base_model": "meta-llama/Llama-2-70b-hf",
        "lora": {
            "r": 16,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "bias": "none",
            "task_type": "CAUSAL_LM",
        },
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
        },
        "training": {
            "num_train_epochs": 1,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "learning_rate": 5.0e-5,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "weight_decay": 0.001,
            "max_grad_norm": 0.3,
            "max_seq_length": 1024,
            "fp16": False,
            "bf16": True,
            "logging_steps": 5,
            "save_strategy": "steps",
            "save_steps": 100,
            "optim": "paged_adamw_32bit",
            "gradient_checkpointing": True,
        },
    },
}

# ---------------------------------------------------------------------------
# Validation constraints
# ---------------------------------------------------------------------------
HYPERPARAM_RULES: dict[str, dict[str, Any]] = {
    "lora.r": {"type": int, "min": 1, "max": 256, "desc": "LoRA rank"},
    "lora.lora_alpha": {"type": int, "min": 1, "max": 512, "desc": "LoRA alpha"},
    "lora.lora_dropout": {"type": float, "min": 0.0, "max": 0.9, "desc": "LoRA dropout"},
    "training.learning_rate": {"type": float, "min": 1e-7, "max": 1e-1, "desc": "Learning rate"},
    "training.num_train_epochs": {"type": int, "min": 1, "max": 100, "desc": "Training epochs"},
    "training.per_device_train_batch_size": {"type": int, "min": 1, "max": 128, "desc": "Batch size"},
    "training.gradient_accumulation_steps": {"type": int, "min": 1, "max": 256, "desc": "Gradient accumulation"},
    "training.warmup_ratio": {"type": float, "min": 0.0, "max": 0.5, "desc": "Warmup ratio"},
    "training.weight_decay": {"type": float, "min": 0.0, "max": 1.0, "desc": "Weight decay"},
    "training.max_grad_norm": {"type": float, "min": 0.01, "max": 10.0, "desc": "Max gradient norm"},
    "training.max_seq_length": {"type": int, "min": 64, "max": 131072, "desc": "Max sequence length"},
}


def _get_nested(d: dict, dotpath: str) -> Any:
    """Get a value from nested dict using dot notation."""
    keys = dotpath.split(".")
    current = d
    for k in keys:
        if not isinstance(current, dict) or k not in current:
            return None
        current = current[k]
    return current


class ConfigValidationError(Exception):
    """Raised when config validation fails."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__(f"Config validation failed with {len(errors)} error(s):\n" +
                         "\n".join(f"  - {e}" for e in errors))


class TrainingConfig:
    """Manage and validate LoRA training configurations."""

    def __init__(self, data: dict[str, Any] | None = None):
        self.data = data or {}

    @classmethod
    def from_template(cls, template_name: str) -> "TrainingConfig":
        """Create config from a built-in template."""
        if template_name not in TEMPLATES:
            available = ", ".join(sorted(TEMPLATES.keys()))
            raise ValueError(
                f"Unknown template '{template_name}'. Available: {available}"
            )
        return cls(copy.deepcopy(TEMPLATES[template_name]))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingConfig":
        """Load config from YAML file."""
        path = Path(path)
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(data)

    @classmethod
    def list_templates(cls) -> list[dict[str, str]]:
        """List available built-in templates."""
        return [
            {"name": name, "method": t["method"], "description": t["description"]}
            for name, t in TEMPLATES.items()
        ]

    def validate(self) -> list[str]:
        """Validate hyperparameters. Returns list of warnings/errors."""
        errors: list[str] = []

        # Required top-level keys
        for key in ("lora", "training"):
            if key not in self.data:
                errors.append(f"Missing required section: '{key}'")

        if errors:
            return errors

        # Validate individual hyperparameters
        for dotpath, rule in HYPERPARAM_RULES.items():
            value = _get_nested(self.data, dotpath)
            if value is None:
                continue  # Optional fields

            if not isinstance(value, (rule["type"], int if rule["type"] is float else type(None))):
                errors.append(
                    f"{dotpath}: expected {rule['type'].__name__}, got {type(value).__name__}"
                )
                continue

            val_float = float(value)
            if val_float < rule["min"]:
                errors.append(
                    f"{dotpath} ({rule['desc']}): {value} < minimum {rule['min']}"
                )
            if val_float > rule["max"]:
                errors.append(
                    f"{dotpath} ({rule['desc']}): {value} > maximum {rule['max']}"
                )

        # Cross-field validation
        lora = self.data.get("lora", {})
        r = lora.get("r", 0)
        alpha = lora.get("lora_alpha", 0)
        if r > 0 and alpha > 0 and alpha / r > 4:
            errors.append(
                f"lora_alpha/r ratio ({alpha}/{r}={alpha/r:.1f}) is unusually high. "
                "Typical range: 0.5-2.0. Consider lowering lora_alpha."
            )

        training = self.data.get("training", {})
        if training.get("fp16") and training.get("bf16"):
            errors.append("Both fp16 and bf16 are True. Choose one.")

        return errors

    def validate_strict(self) -> None:
        """Validate and raise on any errors."""
        errors = self.validate()
        if errors:
            raise ConfigValidationError(errors)

    def override(self, **kwargs: Any) -> "TrainingConfig":
        """Override config values using dot-notation keys."""
        for dotpath, value in kwargs.items():
            keys = dotpath.split(".")
            d = self.data
            for k in keys[:-1]:
                if k not in d:
                    d[k] = {}
                d = d[k]
            d[keys[-1]] = value
        return self

    def save(self, path: str | Path) -> Path:
        """Save config to YAML."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.data, f, default_flow_style=False, sort_keys=False)
        return path

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)
