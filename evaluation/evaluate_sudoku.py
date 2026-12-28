"""Evaluate a local 4-bit model or an OpenRouter model on full-grid Sudoku.

This evaluator is intentionally independent of the training pipeline:
it uses a frozen zero-shot prompt and writes
raw per-example predictions so formatting failures remain inspectable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import openrouter_client


MODEL_ID = "Qwen/Qwen3.5-2B"
MODEL_REVISIONS = {
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "LiquidAI/LFM2.5-2.6B": "654f9463ce32b05d0429d76fe1f580b27d4c1ac0",
}
MAX_INPUT_TOKENS = 512
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
# Nine rows of nine digit tokens plus eight newline tokens. Keeping the cap at
# the first complete grid prevents a model that does not emit EOS from
# appending another grid and being rejected as malformed.
DEFAULT_MAX_NEW_TOKENS = 89


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("artifacts/datasets/validation/sudoku-eval-v1/eval-v1.metadata.jsonl"),
    )
    parser.add_argument(
        "--predictions",
        type=Path,
    )
    parser.add_argument(
        "--metrics",
        type=Path,
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sampling", choices=("first", "balanced"), default="first")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, help="Local default: 89; OpenRouter: OPENROUTER_MAX_TOKENS or 8192, including reasoning.")
    parser.add_argument("--provider", choices=("local", "openrouter"), default="local")
    parser.add_argument("--model-id", help="Local default: Qwen/Qwen3.5-2B; OpenRouter default: OPENROUTER_MODEL.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--estimate-cost", action="store_true", help="Read public model pricing only; do not send inference requests.")
    parser.add_argument("--estimated-input-tokens", type=int, default=200)
    parser.add_argument("--estimated-output-tokens", type=int, default=2048, help="Billed output including hidden reasoning, for the cost estimate.")
    parser.add_argument("--revision")
    parser.add_argument(
        "--adapter",
        type=Path,
        help="Optional saved PEFT adapter to attach to the quantized base model.",
    )
    parser.add_argument(
        "--prompt",
        choices=("direct", "rules"),
        default="direct",
        help="Prompt protocol to evaluate.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_dataset(path: Path, limit: int | None, sampling: str = "first", seed: int = 42) -> list[dict[str, Any]]:
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be greater than zero")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = row.get("id")
            puzzle = row.get("puzzle")
            solution = row.get("solution")
            if (
                not isinstance(item_id, str)
                or item_id in seen
                or not isinstance(puzzle, str)
                or len(puzzle) != 81
                or any(character not in "0123456789" for character in puzzle)
                or not isinstance(solution, str)
                or len(solution) != 81
                or any(character not in "123456789" for character in solution)
            ):
                raise ValueError(f"invalid or duplicate dataset row at {path}:{line_number}")
            seen.add(item_id)
            rows.append(row)
            if sampling == "first" and limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"dataset is empty: {path}")
    if sampling == "first" or limit is None:
        return rows
    if sampling != "balanced":
        raise ValueError(f"unknown sampling strategy: {sampling}")
    if limit > len(rows):
        raise ValueError(f"requested {limit} examples but dataset has only {len(rows)}")
    bands: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not isinstance(row.get("band"), str):
            raise ValueError("balanced sampling requires a band on every dataset row")
        bands[row["band"]].append(row)
    rng = random.Random(seed)
    selected: set[str] = set()
    for index, band in enumerate(sorted(bands)):
        count = limit // len(bands) + (index < limit % len(bands))
        if len(bands[band]) < count:
            raise ValueError(f"not enough examples in band {band} for balanced sampling")
        selected.update(row["id"] for row in rng.sample(bands[band], count))
    return [row for row in rows if row["id"] in selected]


def dataset_fingerprint(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            f"{row['id']}|{row.get('band')}|{row['puzzle']}|{row['solution']}|{row.get('score')}\n".encode()
        )
    return digest.hexdigest()


DIRECT_SYSTEM_PROMPT = (
    "Solve the standard 9x9 Sudoku puzzle. Reply with exactly 81 digits in "
    "row-major order. Use only digits 1-9. Do not include zeroes, spaces, "
    "punctuation, explanations, Markdown, or any other text."
)


RULES_SYSTEM_PROMPT = (
    "Solve a standard 9x9 Sudoku. Sudoku rules: the grid has nine rows and "
    "nine columns, divided into nine 3x3 boxes. Every row must contain each "
    "digit 1 through 9 exactly once. Every column must contain each digit 1 "
    "through 9 exactly once. Every 3x3 box must contain each digit 1 through "
    "9 exactly once. Digits already given in the puzzle are fixed and must "
    "not be changed. Fill every empty cell so that all three constraints hold. "
    "Reply with exactly 81 solution digits in row-major order. Use only digits "
    "1-9. Do not include zeroes, spaces, punctuation, explanations, Markdown, "
    "or any other text."
)

PROMPTS = {
    "direct": ("sudoku-zero-shot-v1", DIRECT_SYSTEM_PROMPT),
    "rules": ("sudoku-rules-zero-shot-v1", RULES_SYSTEM_PROMPT),
}


def prompt_messages(puzzle: str, system_prompt: str) -> list[dict[str, str]]:
    rows = "\n".join(puzzle[index : index + 9] for index in range(0, 81, 9))
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": "Solve this puzzle. 0 denotes an empty cell:\n" + rows,
        },
    ]


def is_lfm_model(model_id: str) -> bool:
    return model_id.casefold().startswith("liquidai/lfm2")


def chat_template_kwargs(model_id: str) -> dict[str, bool]:
    if is_lfm_model(model_id):
        return {}
    return {"enable_thinking": False}


def model_revision(model_id: str, requested: str | None) -> str | None:
    if requested is not None:
        return requested
    return MODEL_REVISIONS.get(model_id)


def quantization_config() -> Any:
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_base_model(
    model_id: str, revision: str | None, local_files_only: bool
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the 4-bit baseline")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The 4-bit baseline requires BF16 GPU support")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, local_files_only=local_files_only
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quantization_config(),
        device_map={"": 0},
        local_files_only=local_files_only,
    )
    model.eval()
    return model, tokenizer


def generate_batch(
    model: Any,
    tokenizer: Any,
    puzzles: list[str],
    system_prompt: str,
    max_new_tokens: int,
    model_id: str,
) -> list[dict[str, Any]]:
    import torch

    prompts = [
        tokenizer.apply_chat_template(
            prompt_messages(puzzle, system_prompt),
            tokenize=False,
            add_generation_prompt=True,
            **chat_template_kwargs(model_id),
        )
        for puzzle in puzzles
    ]
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
    )
    if inputs["input_ids"].shape[1] > MAX_INPUT_TOKENS:
        raise ValueError("Sudoku prompt exceeded the 512-token input budget")
    device = next(model.parameters()).device
    inputs = inputs.to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.generate(
            **inputs,
            do_sample=False,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = output[:, inputs["input_ids"].shape[1] :]
    results: list[dict[str, Any]] = []
    for tokens in generated:
        token_ids = tokens.detach().cpu().tolist()
        raw_output = tokenizer.decode(token_ids, skip_special_tokens=False)
        generated_text = tokenizer.decode(token_ids, skip_special_tokens=True)
        if is_lfm_model(model_id) and "</think>" in generated_text:
            generated_text = generated_text.rsplit("</think>", 1)[-1].strip()
        results.append(
            {
                "generated_token_ids": token_ids,
                "raw_output": raw_output,
                "generated_text": generated_text,
            }
        )
    return results


def valid_solution(value: str) -> bool:
    if len(value) != 81 or any(character not in "123456789" for character in value):
        return False
    for row in range(9):
        if len(set(value[row * 9 : row * 9 + 9])) != 9:
            return False
    for column in range(9):
        if len({value[row * 9 + column] for row in range(9)}) != 9:
            return False
    for box_row in range(3):
        for box_column in range(3):
            cells = [
                value[(box_row * 3 + row) * 9 + box_column * 3 + column]
                for row in range(3)
                for column in range(3)
            ]
            if len(set(cells)) != 9:
                return False
    return True


def score_prediction(puzzle: str, solution: str, generated_text: str) -> dict[str, Any]:
    stripped = generated_text.strip()
    normalized = "".join(stripped.split())
    parseable = len(normalized) == 81 and all(character in "123456789" for character in normalized)
    valid = parseable and valid_solution(normalized)
    clues_preserved = parseable and all(
        clue == "0" or clue == normalized[index]
        for index, clue in enumerate(puzzle)
    )
    exact = normalized == solution
    strict_exact = stripped == solution
    blank_total = puzzle.count("0") if parseable else 0
    blank_correct = (
        sum(puzzle[index] == "0" and normalized[index] == solution[index] for index in range(81))
        if parseable
        else 0
    )
    return {
        "normalized_output": normalized,
        "parseable": parseable,
        "valid_solution": valid,
        "clues_preserved": clues_preserved,
        "valid_with_clues": valid and clues_preserved,
        "exact_solution": exact,
        "strict_exact_solution": strict_exact,
        "blank_cells": blank_total,
        "correct_blank_cells": blank_correct,
    }


def wilson_interval(successes: int, total: int) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    def one(group: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(group)
        parseable = sum(item["parseable"] for item in group)
        valid = sum(item["valid_solution"] for item in group)
        clues = sum(item["clues_preserved"] for item in group)
        valid_with_clues = sum(item["valid_with_clues"] for item in group)
        exact = sum(item["exact_solution"] for item in group)
        strict = sum(item["strict_exact_solution"] for item in group)
        blank_total = sum(item["blank_cells"] for item in group)
        blank_correct = sum(item["correct_blank_cells"] for item in group)

        def fraction(numerator: int, denominator: int) -> float:
            return numerator / denominator if denominator else 0.0

        return {
            "count": count,
            "parse_rate": fraction(parseable, count),
            "valid_solution_rate": fraction(valid, count),
            "clue_preservation_rate_among_parseable": fraction(clues, parseable),
            "valid_with_clues_rate": fraction(valid_with_clues, count),
            "exact_solution_accuracy": fraction(exact, count),
            "strict_exact_accuracy": fraction(strict, count),
            "exact_accuracy_ci95": wilson_interval(exact, count),
            "blank_cell_accuracy_among_parseable": fraction(blank_correct, blank_total),
        }

    by_band: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_band[record["band"]].append(record)
    return {"overall": one(records), "by_band": {band: one(rows) for band, rows in sorted(by_band.items())}}


def load_existing(path: Path, dataset_hash: str) -> dict[str, dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return existing
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("dataset_sha256") != dataset_hash:
                raise ValueError(f"prediction file has a different dataset at line {line_number}")
            if record["id"] in existing:
                raise ValueError(f"duplicate prediction id at line {line_number}")
            existing[record["id"]] = record
    return existing


def validate_resume(records: dict[str, dict[str, Any]], expected: dict[str, Any]) -> None:
    for record in records.values():
        for key, value in expected.items():
            actual = record.get(key, "local" if key == "provider" else None)
            if actual != value:
                raise ValueError(f"cannot resume: {key} differs for prediction {record['id']}")


def main() -> None:
    args = parse_args()
    remote = args.provider == "openrouter"
    if args.batch_size <= 0 or (args.max_new_tokens is not None and args.max_new_tokens <= 0):
        raise SystemExit("--batch-size and --max-new-tokens must be greater than zero")
    if args.resume and args.overwrite:
        raise SystemExit("--resume and --overwrite cannot be combined")
    if args.estimate_cost and not remote:
        raise SystemExit("--estimate-cost requires --provider openrouter")
    if remote and (args.adapter or args.revision or args.local_files_only):
        raise SystemExit("local adapter/revision/cache options cannot be used with OpenRouter")
    rows = read_dataset(args.dataset, args.limit, args.sampling, args.seed)
    dataset_hash = dataset_fingerprint(rows)
    prompt_version, system_prompt = PROMPTS[args.prompt]
    config = None
    info = None
    if remote:
        openrouter_client.load_env(args.env_file)
        config = openrouter_client.config_from_env(args.model_id, args.max_new_tokens, args.reasoning_effort)
        args.model_id = config["model"]
        args.max_new_tokens = config["max_tokens"]
        info = openrouter_client.model_info(config)
        if args.estimate_cost:
            if args.estimated_input_tokens <= 0 or not 0 < args.estimated_output_tokens <= args.max_new_tokens:
                raise SystemExit("estimated input tokens must be positive and output tokens must be between 1 and the output cap")
            estimate = openrouter_client.estimate_cost(
                info, len(rows), args.estimated_input_tokens, args.estimated_output_tokens, args.max_new_tokens
            )
            print(json.dumps({**estimate, "dataset_sha256": dataset_hash, "sampling": args.sampling, "seed": args.seed}, indent=2))
            return
        if not config["api_key"]:
            raise SystemExit("OPENROUTER_API_KEY is missing from the environment")
        if args.batch_size != 1:
            raise SystemExit("--batch-size must be 1 for OpenRouter")
        body = openrouter_client.request_body([], config, info)
        generation_config = {key: value for key, value in body.items() if key not in {"model", "messages"}}
    else:
        args.model_id = args.model_id or MODEL_ID
        args.max_new_tokens = args.max_new_tokens or DEFAULT_MAX_NEW_TOKENS
        generation_config = {"do_sample": False, "repetition_penalty": 1.0, "max_new_tokens": args.max_new_tokens}
    revision = None if remote else model_revision(args.model_id, args.revision)
    quantization = None if remote else "4-bit NF4, double quantization, BF16 compute"
    identity = {
        "provider": args.provider,
        "model_id": args.model_id,
        "model_revision": revision,
        "adapter": str(args.adapter) if args.adapter is not None else None,
        "prompt_variant": args.prompt,
        "prompt_version": prompt_version,
        "generation": generation_config,
    }
    output_dir = Path("artifacts/results/validation/solving")
    label = "openrouter." + "".join(character if character.isalnum() or character in "-_." else "_" for character in args.model_id) if remote else "base-4bit"
    args.predictions = args.predictions or output_dir / f"predictions.{label}.jsonl"
    args.metrics = args.metrics or output_dir / f"metrics.{label}.json"
    if args.predictions.exists() and not args.resume and not args.overwrite:
        raise SystemExit("prediction file exists; use --resume or --overwrite")
    if args.predictions.resolve() == args.metrics.resolve() or args.dataset.resolve() in {args.predictions.resolve(), args.metrics.resolve()}:
        raise SystemExit("dataset, predictions, and metrics must use distinct paths")
    if args.overwrite and args.predictions.exists():
        args.predictions.unlink()
    existing = load_existing(args.predictions, dataset_hash) if args.resume else {}
    validate_resume(existing, identity)
    pending = [row for row in rows if row["id"] not in existing]

    started = time.perf_counter()
    model = None
    peak_memory = None
    if pending:
        if not remote:
            import torch
            from peft import PeftModel

            model, tokenizer = load_base_model(args.model_id, revision, args.local_files_only)
            if args.adapter is not None:
                if not args.adapter.exists():
                    raise FileNotFoundError(f"adapter directory does not exist: {args.adapter}")
                model = PeftModel.from_pretrained(model, str(args.adapter))
            torch.cuda.reset_peak_memory_stats()
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("a", encoding="utf-8") as stream:
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start : start + args.batch_size]
                generation_started = time.perf_counter()
                if remote:
                    generations = [openrouter_client.generate(prompt_messages(batch[0]["puzzle"], system_prompt), config, info)]
                else:
                    generations = generate_batch(
                        model, tokenizer, [row["puzzle"] for row in batch],
                        system_prompt, args.max_new_tokens, args.model_id,
                    )
                generation_seconds = time.perf_counter() - generation_started
                for row, generation in zip(batch, generations):
                    scored = score_prediction(
                        row["puzzle"], row["solution"], generation["generated_text"]
                    )
                    record = {
                        "id": row["id"],
                        "band": row.get("band"),
                        "puzzle": row["puzzle"],
                        "solution": row["solution"],
                        "score": row.get("score"),
                        "dataset_sha256": dataset_hash,
                        **identity,
                        "quantization": quantization,
                        "generation_seconds_batch": generation_seconds,
                        **generation,
                        **scored,
                    }
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
                    existing[row["id"]] = record
                stream.flush()
                print(f"evaluated {min(start + args.batch_size, len(pending))}/{len(pending)}", flush=True)
                if remote and start + args.batch_size < len(pending):
                    time.sleep(config["request_delay"])
        if not remote:
            peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024)

    ordered_records = [existing[row["id"]] for row in rows]
    elapsed = time.perf_counter() - started
    metrics = {
        "schema": "sudoku-baseline-metrics-v1",
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_hash,
        "predictions": str(args.predictions),
        "provider": args.provider,
        "model_id": args.model_id,
        "model_revision": revision,
        "adapter": str(args.adapter) if args.adapter is not None else None,
        "quantization": quantization,
        "sampling": args.sampling,
        "seed": args.seed,
        "example_ids": [row["id"] for row in rows],
        "prompt_variant": args.prompt,
        "prompt_version": prompt_version,
        "system_prompt": system_prompt,
        "input_format": "nine rows of nine digits; 0 denotes an empty cell",
        "decoding": {
            **generation_config,
            "batch_size": args.batch_size,
        },
        "examples": len(ordered_records),
        "elapsed_seconds": elapsed,
        "peak_memory_allocated_mib": peak_memory,
        **summarize(ordered_records),
    }
    if remote:
        metrics["usage"] = openrouter_client.summarize_usage(ordered_records)
        metrics["catalog_pricing"] = info["pricing"]
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
