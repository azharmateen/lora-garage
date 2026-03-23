"""Training wrapper: generates ready-to-run HuggingFace PEFT training scripts."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any


def generate_training_script(
    config: dict[str, Any],
    dataset_dir: str | Path,
    output_dir: str | Path,
    script_path: str | Path | None = None,
) -> str:
    """Generate a complete, ready-to-run training script from config.

    This does NOT execute training -- it produces a Python script that the user
    can run on their GPU machine with the appropriate environment.

    Args:
        config: Training configuration dict (from TrainingConfig.to_dict()).
        dataset_dir: Path to directory containing train.jsonl, val.jsonl.
        output_dir: Where the trained adapter will be saved.
        script_path: If provided, write the script to this file.

    Returns:
        The generated script as a string.
    """
    dataset_dir = str(Path(dataset_dir).resolve())
    output_dir = str(Path(output_dir).resolve())

    method = config.get("method", "qlora")
    base_model = config.get("base_model", "meta-llama/Llama-2-7b-hf")
    lora_cfg = config.get("lora", {})
    quant_cfg = config.get("quantization", None)
    train_cfg = config.get("training", {})

    # Build the quantization block
    if quant_cfg and method == "qlora":
        quant_block = textwrap.dedent(f"""\
        # Quantization config for QLoRA
        from transformers import BitsAndBytesConfig
        import torch

        bnb_config = BitsAndBytesConfig(
            load_in_4bit={quant_cfg.get('load_in_4bit', True)},
            bnb_4bit_compute_dtype=torch.{quant_cfg.get('bnb_4bit_compute_dtype', 'bfloat16')},
            bnb_4bit_quant_type="{quant_cfg.get('bnb_4bit_quant_type', 'nf4')}",
            bnb_4bit_use_double_quant={quant_cfg.get('bnb_4bit_use_double_quant', True)},
        )
        """)
        model_load = textwrap.dedent(f"""\
        model = AutoModelForCausalLM.from_pretrained(
            "{base_model}",
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.config.pretraining_tp = 1
        """)
    else:
        quant_block = "# Full-precision LoRA (no quantization)\nimport torch\n"
        dtype = "torch.float16" if train_cfg.get("fp16") else "torch.bfloat16"
        model_load = textwrap.dedent(f"""\
        model = AutoModelForCausalLM.from_pretrained(
            "{base_model}",
            torch_dtype={dtype},
            device_map="auto",
            trust_remote_code=True,
        )
        model.config.use_cache = False
        """)

    # LoRA config
    target_modules_str = json.dumps(lora_cfg.get("target_modules", ["q_proj", "v_proj"]))
    lora_block = textwrap.dedent(f"""\
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

    lora_config = LoraConfig(
        r={lora_cfg.get('r', 64)},
        lora_alpha={lora_cfg.get('lora_alpha', 16)},
        lora_dropout={lora_cfg.get('lora_dropout', 0.05)},
        target_modules={target_modules_str},
        bias="{lora_cfg.get('bias', 'none')}",
        task_type=TaskType.{lora_cfg.get('task_type', 'CAUSAL_LM')},
    )
    """)

    if method == "qlora":
        prepare_line = "model = prepare_model_for_kbit_training(model)"
    else:
        prepare_line = "# Full LoRA: no kbit preparation needed"

    # Training arguments
    max_seq = train_cfg.get("max_seq_length", 2048)
    training_args_str = _build_training_args(train_cfg, output_dir)

    # Assemble the full script
    script = textwrap.dedent(f"""\
    #!/usr/bin/env python3
    \"\"\"Auto-generated LoRA training script by lora-garage.

    Base model: {base_model}
    Method:     {method}
    Dataset:    {dataset_dir}
    Output:     {output_dir}

    Requirements:
        pip install transformers peft datasets trl accelerate bitsandbytes
    \"\"\"

    import json
    from pathlib import Path

    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
    )
    from trl import SFTTrainer

    {quant_block}

    # ---------------------------------------------------------------------------
    # 1. Load tokenizer
    # ---------------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained("{base_model}", trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ---------------------------------------------------------------------------
    # 2. Load model
    # ---------------------------------------------------------------------------
    {model_load}

    # ---------------------------------------------------------------------------
    # 3. LoRA configuration
    # ---------------------------------------------------------------------------
    {lora_block}
    {prepare_line}
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---------------------------------------------------------------------------
    # 4. Load dataset
    # ---------------------------------------------------------------------------
    def load_jsonl(path: str) -> Dataset:
        data = []
        with open(path, "r") as f:
            for line in f:
                obj = json.loads(line.strip())
                # Support common formats: instruction/input/output OR prompt/completion
                if "instruction" in obj:
                    text = f"### Instruction:\\n{{obj['instruction']}}\\n\\n"
                    if obj.get("input"):
                        text += f"### Input:\\n{{obj['input']}}\\n\\n"
                    text += f"### Response:\\n{{obj.get('output', '')}}"
                elif "prompt" in obj:
                    text = f"### Prompt:\\n{{obj['prompt']}}\\n\\n### Response:\\n{{obj.get('completion', obj.get('response', ''))}}"
                else:
                    # Fallback: concatenate all values
                    text = "\\n".join(str(v) for v in obj.values())
                data.append({{"text": text}})
        return Dataset.from_list(data)

    dataset_dir = Path("{dataset_dir}")
    train_dataset = load_jsonl(str(dataset_dir / "train.jsonl"))
    val_dataset = load_jsonl(str(dataset_dir / "val.jsonl"))

    print(f"Train samples: {{len(train_dataset)}}")
    print(f"Val samples:   {{len(val_dataset)}}")

    # ---------------------------------------------------------------------------
    # 5. Training
    # ---------------------------------------------------------------------------
    {training_args_str}

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=lora_config,
        max_seq_length={max_seq},
        tokenizer=tokenizer,
        args=training_args,
        dataset_text_field="text",
    )

    print("Starting training...")
    trainer.train()

    # ---------------------------------------------------------------------------
    # 6. Save adapter
    # ---------------------------------------------------------------------------
    trainer.model.save_pretrained("{output_dir}")
    tokenizer.save_pretrained("{output_dir}")
    print(f"Adapter saved to: {output_dir}")

    # Save training config alongside adapter
    import yaml
    config_data = {json.dumps({"method": method, "base_model": base_model})}
    with open(Path("{output_dir}") / "lora_garage_config.yaml", "w") as f:
        yaml.dump(config_data, f)
    print("Training config saved.")
    """)

    if script_path:
        script_path = Path(script_path)
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text(script)
        script_path.chmod(0o755)

    return script


def _build_training_args(train_cfg: dict[str, Any], output_dir: str) -> str:
    """Build the TrainingArguments block."""
    lines = [
        'training_args = TrainingArguments(',
        f'    output_dir="{output_dir}",',
        f'    num_train_epochs={train_cfg.get("num_train_epochs", 3)},',
        f'    per_device_train_batch_size={train_cfg.get("per_device_train_batch_size", 4)},',
        f'    per_device_eval_batch_size={train_cfg.get("per_device_train_batch_size", 4)},',
        f'    gradient_accumulation_steps={train_cfg.get("gradient_accumulation_steps", 4)},',
        f'    learning_rate={train_cfg.get("learning_rate", 2e-4)},',
        f'    lr_scheduler_type="{train_cfg.get("lr_scheduler_type", "cosine")}",',
        f'    warmup_ratio={train_cfg.get("warmup_ratio", 0.03)},',
        f'    weight_decay={train_cfg.get("weight_decay", 0.001)},',
        f'    max_grad_norm={train_cfg.get("max_grad_norm", 0.3)},',
        f'    fp16={train_cfg.get("fp16", False)},',
        f'    bf16={train_cfg.get("bf16", True)},',
        f'    logging_steps={train_cfg.get("logging_steps", 10)},',
        f'    save_strategy="{train_cfg.get("save_strategy", "epoch")}",',
        f'    optim="{train_cfg.get("optim", "paged_adamw_32bit")}",',
        f'    gradient_checkpointing={train_cfg.get("gradient_checkpointing", True)},',
        '    evaluation_strategy="epoch",',
        '    report_to="none",',
        '    seed=42,',
        ')',
    ]

    save_steps = train_cfg.get("save_steps")
    if save_steps and train_cfg.get("save_strategy") == "steps":
        lines.insert(-1, f'    save_steps={save_steps},')

    return "\n".join(lines)


def generate_inference_script(
    adapter_dir: str | Path,
    base_model: str,
    script_path: str | Path | None = None,
) -> str:
    """Generate a script for loading and using a trained adapter."""
    adapter_dir = str(Path(adapter_dir).resolve())

    script = textwrap.dedent(f"""\
    #!/usr/bin/env python3
    \"\"\"Inference script for LoRA adapter.

    Adapter: {adapter_dir}
    Base:    {base_model}
    \"\"\"

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Load base model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained("{base_model}", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "{base_model}",
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load LoRA adapter
    model = PeftModel.from_pretrained(model, "{adapter_dir}")
    model.eval()

    # Interactive inference loop
    print("LoRA adapter loaded. Type your prompt (or 'quit' to exit):")
    while True:
        prompt = input("\\n> ").strip()
        if prompt.lower() in ("quit", "exit", "q"):
            break

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(response)
    """)

    if script_path:
        script_path = Path(script_path)
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text(script)
        script_path.chmod(0o755)

    return script
