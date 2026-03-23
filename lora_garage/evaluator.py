"""Evaluation harness: run eval prompts, compare outputs, score, generate report."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EvalResult:
    prompt: str
    expected: str
    actual: str
    scores: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    results: list[EvalResult] = field(default_factory=list)
    aggregate_scores: dict[str, float] = field(default_factory=dict)
    total_prompts: int = 0

    def summary(self) -> str:
        lines = [
            "=== Evaluation Report ===",
            f"Total prompts evaluated: {self.total_prompts}",
            "",
            "Aggregate Scores:",
        ]
        for metric, score in sorted(self.aggregate_scores.items()):
            lines.append(f"  {metric:20s}: {score:.4f}")

        lines.append("")
        lines.append("Per-prompt Results:")
        lines.append(f"{'#':>3}  {'ExactMatch':>10}  {'BLEU':>8}  {'LenRatio':>8}  Prompt (first 50 chars)")
        lines.append("-" * 90)
        for i, r in enumerate(self.results):
            prompt_short = r.prompt[:50].replace("\n", " ")
            em = r.scores.get("exact_match", 0.0)
            bleu = r.scores.get("bleu", 0.0)
            lr = r.scores.get("length_ratio", 0.0)
            lines.append(f"{i+1:>3}  {em:>10.2f}  {bleu:>8.4f}  {lr:>8.2f}  {prompt_short}")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_prompts": self.total_prompts,
            "aggregate_scores": self.aggregate_scores,
            "results": [
                {
                    "prompt": r.prompt,
                    "expected": r.expected,
                    "actual": r.actual,
                    "scores": r.scores,
                    "tags": r.tags,
                }
                for r in self.results
            ],
        }


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def exact_match(expected: str, actual: str) -> float:
    """Return 1.0 if normalized strings match exactly, else 0.0."""
    return 1.0 if _normalize(expected) == _normalize(actual) else 0.0


def _normalize(text: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def bleu_score(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """Compute a simple BLEU score (no smoothing library dependency).

    Uses a basic implementation of modified n-gram precision with brevity penalty.
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if not hyp_tokens:
        return 0.0

    # Brevity penalty
    bp = min(1.0, math.exp(1 - len(ref_tokens) / max(len(hyp_tokens), 1)))

    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = _get_ngrams(ref_tokens, n)
        hyp_ngrams = _get_ngrams(hyp_tokens, n)

        if not hyp_ngrams:
            precisions.append(0.0)
            continue

        # Clipped count
        clipped = 0
        for gram, count in hyp_ngrams.items():
            clipped += min(count, ref_ngrams.get(gram, 0))

        total = sum(hyp_ngrams.values())
        precisions.append(clipped / total if total > 0 else 0.0)

    # Geometric mean of precisions (with smoothing for zeros)
    log_avg = 0.0
    weight = 1.0 / max_n
    for p in precisions:
        if p == 0:
            return 0.0  # BLEU is 0 if any n-gram precision is 0
        log_avg += weight * math.log(p)

    return bp * math.exp(log_avg)


def _get_ngrams(tokens: list[str], n: int) -> Counter:
    """Extract n-grams from token list."""
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def length_ratio(expected: str, actual: str) -> float:
    """Ratio of actual length to expected length."""
    exp_len = len(expected.split())
    act_len = len(actual.split())
    if exp_len == 0:
        return 1.0 if act_len == 0 else 0.0
    return act_len / exp_len


def contains_keywords(expected: str, actual: str) -> float:
    """Fraction of expected keywords found in actual output."""
    expected_words = set(expected.lower().split())
    actual_words = set(actual.lower().split())
    # Filter out short/common words
    keywords = {w for w in expected_words if len(w) > 3}
    if not keywords:
        return 1.0
    found = keywords & actual_words
    return len(found) / len(keywords)


SCORERS = {
    "exact_match": exact_match,
    "bleu": bleu_score,
    "length_ratio": length_ratio,
    "keyword_overlap": contains_keywords,
}


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Run evaluation prompts and score outputs."""

    def __init__(self) -> None:
        self.eval_prompts: list[dict[str, Any]] = []
        self.report = EvalReport()

    def load_eval_set(self, path: str | Path) -> "Evaluator":
        """Load evaluation prompts from YAML or JSONL.

        Expected format (YAML):
          prompts:
            - prompt: "What is 2+2?"
              expected: "4"
              tags: ["math"]
            - prompt: "Translate 'hello' to French"
              expected: "bonjour"
              tags: ["translation"]

        Expected format (JSONL):
          {"prompt": "...", "expected": "...", "tags": [...]}
        """
        path = Path(path)
        if path.suffix in (".yaml", ".yml"):
            with open(path) as f:
                data = yaml.safe_load(f)
            self.eval_prompts = data.get("prompts", [])
        elif path.suffix == ".jsonl":
            with open(path) as f:
                for line in f:
                    if line.strip():
                        self.eval_prompts.append(json.loads(line))
        else:
            raise ValueError(f"Unsupported eval file format: {path.suffix}")
        return self

    def evaluate(
        self,
        outputs: list[str] | dict[str, str] | None = None,
        output_file: str | Path | None = None,
        metrics: list[str] | None = None,
    ) -> EvalReport:
        """Score model outputs against expected answers.

        Args:
            outputs: Either a list of output strings (same order as eval prompts),
                     or a dict mapping prompt->output.
            output_file: JSONL file with {"prompt": ..., "output": ...} lines.
            metrics: Which metrics to compute (default: all).

        Returns:
            EvalReport with scores.
        """
        if not self.eval_prompts:
            raise ValueError("No eval prompts loaded. Call load_eval_set() first.")

        # Build prompt->output mapping
        output_map: dict[str, str] = {}
        if output_file:
            path = Path(output_file)
            with open(path) as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        output_map[obj["prompt"]] = obj.get("output", "")
        elif isinstance(outputs, dict):
            output_map = outputs
        elif isinstance(outputs, list):
            for i, prompt_data in enumerate(self.eval_prompts):
                if i < len(outputs):
                    output_map[prompt_data["prompt"]] = outputs[i]

        active_metrics = metrics or list(SCORERS.keys())
        results: list[EvalResult] = []
        agg: dict[str, list[float]] = {m: [] for m in active_metrics}

        for prompt_data in self.eval_prompts:
            prompt = prompt_data["prompt"]
            expected = prompt_data.get("expected", "")
            actual = output_map.get(prompt, "")
            tags = prompt_data.get("tags", [])

            scores = {}
            for metric_name in active_metrics:
                scorer = SCORERS.get(metric_name)
                if scorer:
                    score = scorer(expected, actual)
                    scores[metric_name] = score
                    agg[metric_name].append(score)

            results.append(EvalResult(
                prompt=prompt,
                expected=expected,
                actual=actual,
                scores=scores,
                tags=tags,
            ))

        # Compute aggregates
        aggregate = {}
        for metric_name, values in agg.items():
            if values:
                aggregate[metric_name] = sum(values) / len(values)
            else:
                aggregate[metric_name] = 0.0

        self.report = EvalReport(
            results=results,
            aggregate_scores=aggregate,
            total_prompts=len(results),
        )
        return self.report

    def save_report(self, path: str | Path) -> Path:
        """Save evaluation report as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.report.to_dict(), f, indent=2, ensure_ascii=False)
        return path

    def create_eval_template(self, path: str | Path) -> Path:
        """Create a template evaluation YAML file."""
        path = Path(path)
        template = {
            "prompts": [
                {
                    "prompt": "What is the capital of France?",
                    "expected": "Paris",
                    "tags": ["geography", "factual"],
                },
                {
                    "prompt": "Write a haiku about programming.",
                    "expected": "Code flows like water\nSilent bugs hide in the depths\nTests catch them at dawn",
                    "tags": ["creative", "poetry"],
                },
                {
                    "prompt": "Explain recursion in one sentence.",
                    "expected": "Recursion is when a function calls itself to solve a smaller version of the same problem until reaching a base case.",
                    "tags": ["technical", "explanation"],
                },
            ]
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(template, f, default_flow_style=False, sort_keys=False)
        return path
