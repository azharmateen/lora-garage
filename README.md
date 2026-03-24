# lora-garage

[![Built with Claude Code](https://img.shields.io/badge/Built%20with-Claude%20Code-blue?logo=anthropic&logoColor=white)](https://claude.ai/code)


Toolkit for managing LoRA adapters: dataset prep, training configs, evaluation, and versioning.

## Features

- **Dataset Preparation** -- Load JSONL/CSV, deduplicate (hash-based), PII scanning (emails, phones, SSNs, credit cards), train/val/test splitting with stats report
- **Config Management** -- Built-in QLoRA and full LoRA templates for 7B/13B/70B models. YAML-based configs with hyperparameter validation
- **Training Script Generation** -- Generates ready-to-run HuggingFace PEFT training scripts with correct arguments (does not require GPU locally)
- **Evaluation Harness** -- Run eval prompts from YAML, compare outputs with exact match, BLEU, length ratio, and keyword overlap scoring
- **Adapter Registry** -- Local versioning with semver, metadata storage, and metric tracking
- **Model Card Generation** -- Auto-generate HuggingFace-style model cards from training config and eval results

## Installation

```bash
pip install lora-garage
```

Or install from source:

```bash
git clone https://github.com/yourusername/lora-garage.git
cd lora-garage
pip install -e .
```

## Quick Start

```bash
# Initialize a project with QLoRA config for 7B models
lora-garage init --template qlora-7b

# Prepare your dataset (dedup, PII scan, split)
lora-garage dataset prepare data/my_data.jsonl --output data/prepared

# Generate training script
lora-garage train --config configs/training.yaml --dataset-dir data/prepared

# Run evaluation
lora-garage eval --eval-set eval/eval_prompts.yaml --outputs eval/model_outputs.jsonl

# Register adapter in local registry
lora-garage publish --name my-adapter --base-model meta-llama/Llama-2-7b-hf --model-card

# List registered adapters
lora-garage list
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `lora-garage init` | Initialize project with config template and directory structure |
| `lora-garage dataset prepare <file>` | Load, deduplicate, PII scan, split, and save dataset |
| `lora-garage train --config <yaml>` | Generate ready-to-run training script |
| `lora-garage eval --eval-set <yaml>` | Evaluate model outputs and generate report card |
| `lora-garage publish --name <name>` | Register adapter version in local registry |
| `lora-garage list` | List all registered adapters |
| `lora-garage templates` | Show available config templates |

## Config Templates

| Template | Method | Description |
|----------|--------|-------------|
| `qlora-7b` | QLoRA | 4-bit quantized LoRA for 7B models (default) |
| `qlora-13b` | QLoRA | 4-bit quantized LoRA for 13B models |
| `qlora-70b` | QLoRA | Minimal VRAM QLoRA for 70B models |
| `full-lora-7b` | LoRA | Full-precision LoRA for 7B models |

## Dataset Format

JSONL with instruction/output fields:

```json
{"instruction": "Translate to French", "input": "Hello", "output": "Bonjour"}
{"instruction": "Summarize", "input": "Long text...", "output": "Summary..."}
```

Or prompt/completion format:

```json
{"prompt": "What is 2+2?", "completion": "4"}
```

## License

MIT
