"""Dataset builder: load, deduplicate, PII scan, split, and report stats."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# PII patterns
# ---------------------------------------------------------------------------
PII_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "phone_us": re.compile(
        r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"
    ),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "ip_address": re.compile(
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
    ),
}


@dataclass
class PIIFinding:
    row_index: int
    field: str
    pattern_name: str
    match: str


@dataclass
class DatasetStats:
    total_rows: int = 0
    unique_rows: int = 0
    duplicates_removed: int = 0
    pii_findings: list[PIIFinding] = field(default_factory=list)
    field_names: list[str] = field(default_factory=list)
    avg_input_length: float = 0.0
    avg_output_length: float = 0.0
    train_size: int = 0
    val_size: int = 0
    test_size: int = 0

    def summary(self) -> str:
        lines = [
            "=== Dataset Statistics ===",
            f"Total rows loaded:      {self.total_rows}",
            f"Unique rows:            {self.unique_rows}",
            f"Duplicates removed:     {self.duplicates_removed}",
            f"Fields:                 {', '.join(self.field_names)}",
            f"Avg input length:       {self.avg_input_length:.1f} chars",
            f"Avg output length:      {self.avg_output_length:.1f} chars",
            f"PII findings:           {len(self.pii_findings)}",
        ]
        if self.pii_findings:
            lines.append("  PII Details:")
            for f in self.pii_findings[:20]:
                lines.append(
                    f"    Row {f.row_index}: [{f.pattern_name}] in '{f.field}' -> {f.match[:40]}"
                )
            if len(self.pii_findings) > 20:
                lines.append(f"    ... and {len(self.pii_findings) - 20} more")
        lines += [
            f"Split sizes:            train={self.train_size}, val={self.val_size}, test={self.test_size}",
        ]
        return "\n".join(lines)


class DatasetBuilder:
    """Load, clean, and split datasets for LoRA fine-tuning."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.stats = DatasetStats()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self, path: str | Path) -> "DatasetBuilder":
        """Load JSONL or CSV file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        suffix = path.suffix.lower()
        if suffix in (".jsonl", ".json"):
            self._load_jsonl(path)
        elif suffix == ".csv":
            self._load_csv(path)
        else:
            raise ValueError(f"Unsupported format: {suffix}. Use .jsonl or .csv")

        self.stats.total_rows = len(self.rows)
        if self.rows:
            self.stats.field_names = list(self.rows[0].keys())
        return self

    def _load_jsonl(self, path: Path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def _load_csv(self, path: Path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.rows.append(dict(row))

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------
    def deduplicate(self) -> "DatasetBuilder":
        """Remove exact duplicate rows using content hashing."""
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for row in self.rows:
            h = hashlib.sha256(
                json.dumps(row, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            if h not in seen:
                seen.add(h)
                unique.append(row)
        self.stats.duplicates_removed = len(self.rows) - len(unique)
        self.stats.unique_rows = len(unique)
        self.rows = unique
        return self

    # ------------------------------------------------------------------
    # PII Scanning
    # ------------------------------------------------------------------
    def scan_pii(self) -> "DatasetBuilder":
        """Scan all text fields for PII patterns."""
        self.stats.pii_findings = []
        for idx, row in enumerate(self.rows):
            for field_name, value in row.items():
                if not isinstance(value, str):
                    continue
                for pattern_name, pattern in PII_PATTERNS.items():
                    for m in pattern.finditer(value):
                        self.stats.pii_findings.append(
                            PIIFinding(
                                row_index=idx,
                                field=field_name,
                                pattern_name=pattern_name,
                                match=m.group(),
                            )
                        )
        return self

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def compute_stats(self) -> "DatasetBuilder":
        """Compute average lengths for common field names."""
        input_fields = {"input", "instruction", "prompt", "question", "text"}
        output_fields = {"output", "response", "answer", "completion", "target"}

        input_lengths: list[int] = []
        output_lengths: list[int] = []

        for row in self.rows:
            for k, v in row.items():
                if not isinstance(v, str):
                    continue
                if k.lower() in input_fields:
                    input_lengths.append(len(v))
                elif k.lower() in output_fields:
                    output_lengths.append(len(v))

        self.stats.avg_input_length = (
            sum(input_lengths) / len(input_lengths) if input_lengths else 0.0
        )
        self.stats.avg_output_length = (
            sum(output_lengths) / len(output_lengths) if output_lengths else 0.0
        )
        return self

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------
    def split(
        self,
        train: float = 0.8,
        val: float = 0.1,
        test: float = 0.1,
        seed: int = 42,
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """Split into train/val/test sets."""
        if abs(train + val + test - 1.0) > 0.01:
            raise ValueError("Split ratios must sum to ~1.0")

        rng = random.Random(seed)
        shuffled = list(self.rows)
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_train = int(n * train)
        n_val = int(n * val)

        train_set = shuffled[:n_train]
        val_set = shuffled[n_train : n_train + n_val]
        test_set = shuffled[n_train + n_val :]

        self.stats.train_size = len(train_set)
        self.stats.val_size = len(val_set)
        self.stats.test_size = len(test_set)

        return train_set, val_set, test_set

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    def save_splits(
        self,
        output_dir: str | Path,
        train_set: list[dict],
        val_set: list[dict],
        test_set: list[dict],
    ) -> dict[str, Path]:
        """Save splits as JSONL files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = {}
        for name, data in [("train", train_set), ("val", val_set), ("test", test_set)]:
            p = output_dir / f"{name}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for row in data:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            paths[name] = p

        return paths

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------
    def prepare(
        self,
        input_path: str | Path,
        output_dir: str | Path,
        train: float = 0.8,
        val: float = 0.1,
        test: float = 0.1,
        seed: int = 42,
    ) -> DatasetStats:
        """Run the full preparation pipeline."""
        self.load(input_path)
        self.deduplicate()
        self.scan_pii()
        self.compute_stats()
        train_set, val_set, test_set = self.split(train, val, test, seed)
        self.save_splits(output_dir, train_set, val_set, test_set)
        return self.stats
