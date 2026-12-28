"""Train a QLoRA model to produce sound, structured Sudoku deductions.

The input is the state-level dataset emitted by
``evaluation/build_sudoku_deduction_dataset.py``.  Its puzzle-level split is
preserved: only rows marked ``train`` are used for training and only rows
marked ``validation`` are used for validation.  The separate benchmark file
is never read by this trainer.

Examples::

    python train_sudoku.py inspect
    python train_sudoku.py smoke --model-id Qwen/Qwen3.5-2B
    python train_sudoku.py smoke --model-id LiquidAI/LFM2.5-2.6B
    python train_sudoku.py run --model-id Qwen/Qwen3.5-2B
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent / "evaluation"))
from deduction_format import chat_kwargs, parse_answer  # noqa: E402


MODEL_ID = "Qwen/Qwen3.5-2B"
MODEL_REVISIONS = {
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "LiquidAI/LFM2.5-2.6B": "654f9463ce32b05d0429d76fe1f580b27d4c1ac0",
    "LiquidAI/LFM3-1.7B": "f382538cba9c99c6706a608e91c567c7b530b751",
}
# Models whose architecture ships as code in the model repository. Loading
# them executes that code, so it is only allowed at the pinned revision above.
# LFM3 needs transformers >= 5.12 (its own environment; see setup_vast.sh).
REMOTE_CODE_MODELS = {"LiquidAI/LFM3-1.7B"}


def remote_code_kwargs(model_id: str, revision: str | None) -> dict[str, bool]:
    if model_id not in REMOTE_CODE_MODELS:
        return {}
    if revision != MODEL_REVISIONS[model_id]:
        raise ValueError(f"{model_id} runs repository code; use the pinned revision {MODEL_REVISIONS[model_id]}")
    return {"trust_remote_code": True}
DEFAULT_INPUT = Path("artifacts/datasets/training/deduction/sudoku-deductions-v1.jsonl")
SEED = 42
MAX_LENGTH = 1024
SYSTEM_PROMPT = (
    "You are a Sudoku deduction engine. Identify one logically sound deduction "
    "from the supplied state. Do not guess or provide a final solution. Return "
    "only the requested JSON deduction."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "smoke", "run"))
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        help="Deduction dataset JSONL; repeat to combine datasets.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--initial-adapter",
        type=Path,
        help="Continue training from a previously saved compatible LoRA adapter.",
    )
    # Additive options for the deduction-v3 GPU runs. Defaults keep the
    # historical behaviour (4-bit QLoRA, rank 16, no checkpoints).
    parser.add_argument(
        "--initial-adapter-mode",
        choices=("continue", "merge"),
        default="continue",
        help="continue: train the given adapter further (rank is fixed by it). "
        "merge: fold it into BF16 base weights, then attach a fresh LoRA.",
    )
    parser.add_argument("--precision", choices=("4bit", "bf16"), default="4bit")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, help="Defaults to twice the rank.")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--lr-scheduler", default="linear")
    parser.add_argument("--max-train-rows", type=int, help="Use only the first N train rows (file order).")
    parser.add_argument("--max-validation-rows", type=int)
    parser.add_argument("--save-steps", type=int, help="Save resumable checkpoints every N steps.")
    parser.add_argument("--eval-steps", type=int, help="Compute validation loss every N steps.")
    parser.add_argument("--resume", action="store_true", help="Resume from the newest checkpoint in the output directory.")
    parser.add_argument("--resume-from", type=Path, help="Full checkpoint to start from if no local checkpoint exists.")
    parser.add_argument("--pause-at-step", type=int, help="Save a pilot and stop without shortening the LR schedule.")
    parser.add_argument("--save-total-limit", type=int)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--dataloader-workers", type=int, default=0)
    parser.add_argument(
        "--allow-truncation",
        action="store_true",
        help="Train even if some examples exceed --max-length (they would lose completion tokens).",
    )
    parser.add_argument(
        "--answer-only-logits",
        action="store_true",
        help="Project only completion positions to the vocabulary (same loss, far less memory).",
    )
    return parser.parse_args()


class AnswerOnlyLogitsTrainer(SFTTrainer):
    """SFTTrainer that projects only the scored (completion) positions to the vocabulary.

    With completion-only loss, prompt positions carry label -100 and contribute
    nothing, yet the stock path still builds [batch, length, vocab] logits.
    With Qwen3.5's 248k vocabulary that tensor dominates training memory. Here a
    pre-hook on the output layer keeps only the hidden states that predict a
    labelled token, so the logits are [scored_tokens, vocab]. The loss is the
    same token-level cross-entropy as transformers' ForCausalLMLoss (sum over
    scored tokens / num_items_in_batch, or the mean when that is not given).
    Logged entropy and token accuracy are computed over the scored tokens.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        mode = "train" if self.model.training else "eval"
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        inputs["use_cache"] = False
        shift_labels = labels[:, 1:]
        scored = shift_labels != -100  # position t predicts token t + 1
        keep = torch.nn.functional.pad(scored, (0, 1), value=False)
        targets = shift_labels[scored]

        def select_scored(_module, args):
            return (args[0][keep],) + tuple(args[1:])

        handle = model.get_output_embeddings().register_forward_pre_hook(select_scored)
        try:
            outputs = model(**inputs)
        finally:
            handle.remove()
        logits = outputs.logits
        if logits.dim() != 2 or logits.shape[0] != targets.numel():
            raise RuntimeError(f"answer-only logits have shape {tuple(logits.shape)}, expected ({targets.numel()}, vocab)")
        loss_sum = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="sum")
        if self.model_accepts_loss_kwargs and num_items_in_batch is not None:
            loss = loss_sum / num_items_in_batch.to(loss_sum.device) if torch.is_tensor(num_items_in_batch) else loss_sum / num_items_in_batch
        else:
            loss = loss_sum / max(targets.numel(), 1)

        with torch.no_grad():
            entropy_sum = logits.new_zeros((), dtype=torch.float32)
            correct = torch.zeros((), dtype=torch.long, device=logits.device)
            for start in range(0, targets.numel(), 512):  # chunked: a full fp32 copy is GBs
                chunk = logits[start : start + 512].detach().float()
                log_probs = torch.log_softmax(chunk, dim=-1)
                entropy_sum += -(log_probs.exp() * log_probs).sum()
                correct += (chunk.argmax(-1) == targets[start : start + 512]).sum()
                del chunk, log_probs
            count = torch.tensor(targets.numel(), device=logits.device)
            entropy = entropy_sum / count.clamp(min=1)
            self._metrics[mode]["entropy"].append(self.accelerator.gather_for_metrics(entropy).mean().item())
            total = self.accelerator.gather_for_metrics(count).sum()
            correct = self.accelerator.gather_for_metrics(correct).sum()
            self._metrics[mode]["mean_token_accuracy"].append((correct / total).item() if total > 0 else 0.0)
        if mode == "train" and "attention_mask" in inputs:
            self._total_train_tokens += self.accelerator.gather_for_metrics(inputs["attention_mask"].sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self._total_train_tokens]
        return (loss, {"loss": loss}) if return_outputs else loss


def validate_row(row: dict[str, Any], source: Path, line_number: int) -> None:
    target = row.get("target_deduction")
    completion = row.get("completion")
    if (
        row.get("schema") != "sudoku-deduction-example"
        or row.get("schema_version") != 1
        or not isinstance(row.get("id"), str)
        or not isinstance(row.get("puzzle"), str)
        or len(row["puzzle"]) != 81
        or any(character not in "0123456789" for character in row["puzzle"])
        or row.get("split") not in {"train", "validation", "test"}
        or not isinstance(row.get("prompt"), str)
        or not row["prompt"]
        or not isinstance(target, dict)
        or not isinstance(completion, str)
    ):
        raise ValueError(f"invalid deduction example at {source}:{line_number}")
    answer_format = row.get("answer_format", "v3")
    if answer_format != "v3":
        # Evidence formats: the completion must convert back to the target.
        if parse_answer(completion, answer_format)[0] != target:
            raise ValueError(f"{answer_format} completion does not match target_deduction at {source}:{line_number}")
        return
    try:
        if json.loads(completion) != target:
            raise ValueError("completion does not match target_deduction")
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid completion at {source}:{line_number}") from error


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                validate_row(row, path, line_number)
                item_id = row["id"]
                if item_id in rows and rows[item_id] != row:
                    raise ValueError(f"conflicting duplicate id: {item_id}")
                rows[item_id] = row
    if not rows:
        raise ValueError("no deduction examples were loaded")
    return list(rows.values())


def split_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    by_split = {
        name: [row for row in rows if row["split"] == name]
        for name in ("train", "validation", "test")
    }
    puzzle_sets = {name: {row["puzzle"] for row in group} for name, group in by_split.items()}
    if puzzle_sets["train"] & puzzle_sets["validation"]:
        raise ValueError("train and validation contain the same puzzle")
    if puzzle_sets["train"] & puzzle_sets["test"]:
        raise ValueError("train and test contain the same puzzle")
    if puzzle_sets["validation"] & puzzle_sets["test"]:
        raise ValueError("validation and test contain the same puzzle")
    if not by_split["train"] or not by_split["validation"]:
        raise ValueError("dataset must contain non-empty train and validation splits")
    counts = {
        "rows": len(rows),
        "train": len(by_split["train"]),
        "validation": len(by_split["validation"]),
        "test": len(by_split["test"]),
        "train_puzzles": len(puzzle_sets["train"]),
        "validation_puzzles": len(puzzle_sets["validation"]),
        "test_puzzles": len(puzzle_sets["test"]),
    }
    return by_split["train"], by_split["validation"], counts


def is_lfm_model(model_id: str) -> bool:
    # LFM2/2.5 open a mandatory thinking block. LFM3 does not: with
    # enable_thinking=False its template pre-fills an empty <think></think>,
    # so it takes the same path as Qwen.
    return model_id.casefold().startswith("liquidai/lfm2")


def chat_template_kwargs(model_id: str, answer_format: str = "v3") -> dict[str, bool]:
    if is_lfm_model(model_id):
        return {}
    # v4think puts its evidence in the thinking block; every other format
    # keeps thinking off (an empty pre-filled block).
    return chat_kwargs(answer_format)


def answer_format_of(rows: list[dict[str, Any]]) -> str:
    formats = {row.get("answer_format", "v3") for row in rows}
    if len(formats) != 1:
        raise ValueError(f"mixed answer formats in one run: {sorted(formats)}")
    return formats.pop()


def format_dataset(dataset: Dataset, tokenizer: Any, model_id: str, answer_format: str = "v3") -> Dataset:
    """Render the evaluator-compatible conversation with completion-only loss."""

    def format_example(example: dict[str, Any]) -> dict[str, str]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
        ]
        kwargs = chat_template_kwargs(model_id, answer_format)
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
        if is_lfm_model(model_id):
            # LFM opens a mandatory thinking block in its generation template.
            return {"prompt": prompt, "completion": "</think>\n" + example["completion"]}

        content = example["completion"]
        if answer_format == "v4think":
            # The completion holds "evidence </think> conclusion"; the generation
            # prompt already opened the block. Qwen's template re-adds "<think>"
            # itself, LFM3's renders the content verbatim, so give it the opener.
            content = "<think>" + content
        full = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": content}],
            tokenize=False,
            **kwargs,
        )
        if not full.startswith(prompt):
            raise ValueError("chat template did not preserve the prompt prefix")
        return {"prompt": prompt, "completion": full[len(prompt) :]}

    return dataset.map(format_example, remove_columns=dataset.column_names)


def training_dataset(rows: list[dict[str, Any]], tokenizer: Any, model_id: str) -> Dataset:
    answer_format = answer_format_of(rows)
    records = [
        {"prompt": row["prompt"], "completion": row["completion"]}
        for row in rows
    ]
    return format_dataset(Dataset.from_list(records), tokenizer, model_id, answer_format)


def quantization_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_model(model_id: str, revision: str | None, precision: str = "4bit") -> tuple[Any, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required for QLoRA training")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("this QLoRA configuration requires a BF16-capable GPU")

    remote = remote_code_kwargs(model_id, revision)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, **remote)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if precision == "4bit":
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            quantization_config=quantization_config(),
            device_map={"": 0},
            **remote,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            device_map={"": 0},
            **remote,
        )
    return model, tokenizer


def token_lengths(dataset: Dataset, tokenizer: Any) -> list[int]:
    return [
        len(tokenizer(row["prompt"] + row["completion"], add_special_tokens=False)["input_ids"])
        for row in dataset
    ]


def model_revision(model_id: str, requested: str | None) -> str | None:
    return requested if requested is not None else MODEL_REVISIONS.get(model_id)


def default_output_dir(model_id: str) -> Path:
    names = {
        "Qwen/Qwen3.5-2B": "qwen3.5-2b",
        "LiquidAI/LFM2.5-2.6B": "lfm2.5-2.6b",
        "LiquidAI/LFM3-1.7B": "lfm3-1.7b",
    }
    name = names.get(model_id, model_id.rsplit("/", 1)[-1].casefold())
    return Path("artifacts/checkpoints/deduction") / f"sudoku-deduction-{name}-qlora"


def fingerprint(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["id"]):
        digest.update(
            f"{row['id']}|{row['puzzle']}|{row['target_rule']}|{row['completion']}\n".encode()
        )
    return digest.hexdigest()


def inspect(args: argparse.Namespace) -> None:
    inputs = args.input or [DEFAULT_INPUT]
    rows = read_jsonl(inputs)
    train_rows, validation_rows, counts = split_rows(rows)
    print(
        json.dumps(
            {
                "model": args.model_id,
                "model_revision": model_revision(args.model_id, args.revision),
                "inputs": [str(path) for path in inputs],
                "counts": counts,
                "train_rules": sorted({row["target_rule"] for row in train_rows}),
                "validation_rules": sorted({row["target_rule"] for row in validation_rows}),
                "example": {
                    "prompt": train_rows[0]["prompt"],
                    "completion": train_rows[0]["completion"],
                },
            },
            indent=2,
        )
    )


class PauseAtStep(TrainerCallback):
    def __init__(self, step: int):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_evaluate = control.should_save = control.should_training_stop = True
        return control


def resume_path(output: Path, resume: bool, fallback: Path | None) -> Path | None:
    # A preemption can leave a partially written newest checkpoint.
    paths = sorted((p for p in output.glob("checkpoint-*") if p.name[11:].isdigit()),
                   key=lambda p: int(p.name[11:]), reverse=True) if resume else []
    for path in paths + ([fallback] if fallback else []):
        required = ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
                    "scheduler.pt", "rng_state.pth", "trainer_state.json")
        if all((path / f).is_file() and (path / f).stat().st_size for f in required):
            try:
                state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
                if path.name == f"checkpoint-{state['global_step']}":
                    return path
            except (ValueError, KeyError):
                pass
    if fallback or paths:
        raise ValueError(f"No complete checkpoint in {output} or at {fallback}")
    return None


def train(args: argparse.Namespace) -> None:
    inputs = args.input or [DEFAULT_INPUT]
    rows = read_jsonl(inputs)
    train_rows, validation_rows, counts = split_rows(rows)
    if args.batch_size < 1 or args.gradient_accumulation < 1:
        raise ValueError("batch and gradient accumulation must be positive")
    if args.epochs <= 0 or args.learning_rate <= 0 or args.max_length <= 0:
        raise ValueError("epochs, learning rate, and max length must be positive")

    if args.max_train_rows is not None:
        train_rows = train_rows[: args.max_train_rows]
    if args.max_validation_rows is not None:
        validation_rows = validation_rows[: args.max_validation_rows]
    if args.initial_adapter_mode == "merge" and args.precision != "bf16":
        raise ValueError("--initial-adapter-mode merge requires --precision bf16")
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_rank

    smoke = args.command == "smoke"
    if smoke:
        train_rows = train_rows[: min(64, len(train_rows))]
        validation_rows = validation_rows[: min(32, len(validation_rows))]
    output_root = args.output_dir or default_output_dir(args.model_id)
    output_dir = output_root.with_name(
        output_root.name + "-smoke" if smoke else output_root.name
    )
    revision = model_revision(args.model_id, args.revision)

    pause = args.pause_at_step
    if pause is not None and (smoke or not 0 < pause < args.max_steps or not args.save_steps):
        raise ValueError("--pause-at-step requires run, --save-steps and a longer --max-steps")
    resume = resume_path(output_dir, args.resume, args.resume_from)
    if args.resume_from:
        pilot = json.loads((args.resume_from.parent / "pilot.json").read_text(encoding="utf-8"))
        if (pilot["dataset_fingerprint"] != fingerprint(train_rows + validation_rows)
                or pilot["configuration"]["learning_rate"] != args.learning_rate
                or pilot["configuration"]["max_steps"] != args.max_steps
                or pilot["model_revision"] != revision):
            raise ValueError("Selected pilot does not match continuation")
    started = time.perf_counter()
    # PEFT can initialize the adapter before Trainer sets its own seed.
    set_seed(args.seed)
    model, tokenizer = load_model(args.model_id, revision, args.precision)
    continue_adapter = args.initial_adapter is not None and args.initial_adapter_mode == "continue"
    if args.initial_adapter is not None:
        if not args.initial_adapter.exists():
            raise FileNotFoundError(
                f"initial adapter directory does not exist: {args.initial_adapter}"
            )
        if continue_adapter:
            model = PeftModel.from_pretrained(
                model, str(args.initial_adapter), is_trainable=True
            )
        else:
            model = PeftModel.from_pretrained(model, str(args.initial_adapter)).merge_and_unload()
            # Evaluators must rebuild the same base: record it next to the
            # adapter (and therefore next to every intermediate checkpoint).
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "merged_base_adapter.json").write_text(
                json.dumps({"merged_base_adapter": str(args.initial_adapter)}, indent=2) + "\n",
                encoding="utf-8",
            )
    torch.cuda.reset_peak_memory_stats()
    train_dataset = training_dataset(train_rows, tokenizer, args.model_id)
    validation_dataset = training_dataset(validation_rows, tokenizer, args.model_id)
    lengths = token_lengths(train_dataset, tokenizer)
    overlength = sum(length > args.max_length for length in lengths)
    if overlength and not args.allow_truncation:
        raise ValueError(
            f"{overlength} training examples exceed --max-length {args.max_length} "
            f"(longest {max(lengths)} tokens); raise --max-length or pass --allow-truncation"
        )

    peft_config = None if continue_adapter else LoraConfig(
        r=args.lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    max_steps = 10 if smoke else args.max_steps
    if max_steps > 0:
        total_steps = max_steps
    else:
        per_epoch = math.ceil(len(train_dataset) / (args.batch_size * args.gradient_accumulation))
        total_steps = math.ceil(per_epoch * args.epochs)
    warmup_steps = round(args.warmup_ratio * total_steps)
    trainer_class = AnswerOnlyLogitsTrainer if args.answer_only_logits else SFTTrainer
    trainer = trainer_class(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        peft_config=peft_config,
        args=SFTConfig(
            output_dir=str(output_dir),
            num_train_epochs=1 if smoke else args.epochs,
            max_steps=10 if smoke else args.max_steps,
            # Converted to steps here: transformers >= 5.20 (needed by LFM3)
            # dropped warmup_ratio, and steps give the same schedule everywhere.
            warmup_steps=warmup_steps,
            lr_scheduler_type=args.lr_scheduler,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            max_length=args.max_length,
            completion_only_loss=True,
            bf16=True,
            gradient_checkpointing=not args.no_gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="steps" if args.eval_steps else "no",
            eval_steps=args.eval_steps,
            save_strategy="steps" if args.save_steps else "no",
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
            dataloader_num_workers=args.dataloader_workers,
            logging_steps=1 if smoke else 10,
            prediction_loss_only=True,
            report_to="none",
            seed=args.seed,
        ),
    )
    trainable = sum(
        parameter.numel()
        for parameter in trainer.model.parameters()
        if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in trainer.model.parameters())
    if pause:
        trainer.add_callback(PauseAtStep(pause))
    if pause and resume == output_dir / f"checkpoint-{pause}":
        # A restart between checkpoint save and pilot.json must not take another step.
        saved = json.loads((resume / "trainer_state.json").read_text(encoding="utf-8"))
        step, history, training = saved["global_step"], saved["log_history"], {}
    else:
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        step, history, training = trainer.state.global_step, trainer.state.log_history, result.metrics
    if max_steps > 0 and step != (pause or total_steps):
        raise RuntimeError(f"Unexpected training stop at {step}")
    if pause:
        checkpoint = output_dir / f"checkpoint-{pause}"
        resume_path(output_dir, False, checkpoint)
        validation = next(row for row in reversed(history)
                          if row["step"] == pause and "eval_loss" in row)
    else:
        validation = trainer.evaluate()

    output_dir.mkdir(parents=True, exist_ok=True)
    if not pause:
        trainer.model.save_pretrained(output_dir, safe_serialization=True)
        tokenizer.save_pretrained(output_dir)
    metrics = {
        "schema": "sudoku-deduction-qlora-training-v1",
        "model": args.model_id,
        "model_revision": revision,
        "input_files": [str(path) for path in inputs],
        "dataset_fingerprint": fingerprint(train_rows + validation_rows),
        "counts": counts
        | {
            "train_used": len(train_rows),
            "validation_used": len(validation_rows),
            "smoke": smoke,
        },
        "configuration": {
            "quantization": (
                "4-bit NF4 with double quantization and BF16 compute"
                if args.precision == "4bit"
                else "none (BF16 weights)"
            ),
            "precision": args.precision,
            "lora_rank": args.lora_rank if not continue_adapter else "from initial adapter",
            "lora_alpha": lora_alpha if not continue_adapter else "from initial adapter",
            "initial_adapter_mode": args.initial_adapter_mode,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "lr_scheduler": args.lr_scheduler,
            "gradient_checkpointing": not args.no_gradient_checkpointing,
            "resumed": bool(resume),
            "seed": args.seed,
            "resume_checkpoint": str(resume) if resume else None,
            "pause_at_step": pause,
            "lora_dropout": 0.05,
            "target_modules": "all-linear",
            "epochs": 1 if smoke else args.epochs,
            "max_steps": 10 if smoke else args.max_steps,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gradient_accumulation": args.gradient_accumulation,
            "max_length": args.max_length,
            "completion_only_loss": True,
            "answer_only_logits": args.answer_only_logits,
            "initial_adapter": (
                str(args.initial_adapter) if args.initial_adapter is not None else None
            ),
        },
        "parameters": {"trainable": trainable, "total": total},
        "token_lengths": {
            "max": max(lengths),
            "mean": sum(lengths) / len(lengths),
            "total_train_tokens_per_epoch": sum(lengths),
            "overlength": overlength,
        },
        "training": training | {"global_step": step},
        "log_history": history,
        "validation": validation,
        "runtime_seconds": time.perf_counter() - started,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    dest = output_dir / ("pilot.json" if pause else "metrics.json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8"
    )
    tmp.replace(dest)
    print(json.dumps({"counts": metrics["counts"], "validation": validation}, indent=2))
    print(f"Saved {dest}")


def main() -> None:
    args = parse_args()
    if args.command == "inspect":
        inspect(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
