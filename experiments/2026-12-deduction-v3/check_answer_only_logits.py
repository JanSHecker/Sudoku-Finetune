"""Check that --answer-only-logits gives the same loss and gradients as the stock path.

Runs one real training batch through TRL's SFTTrainer.compute_loss and through
AnswerOnlyLogitsTrainer.compute_loss (same model, same LoRA weights, same batch)
and compares loss, LoRA gradients and peak memory. Run on the GPU machine:

    python experiments/2026-12-deduction-v3/check_answer_only_logits.py --model-id Qwen/Qwen3.5-2B
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import train_sudoku as ts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=ts.MODEL_ID)
    parser.add_argument("--input", type=Path, default=ROOT / "artifacts/datasets/deduction-v3/train-hardmix.jsonl")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    rows = ts.read_jsonl([args.input])
    train_rows, validation_rows, _ = ts.split_rows(rows)
    model, tokenizer = ts.load_model(args.model_id, ts.model_revision(args.model_id, None), "bf16")
    dataset = ts.training_dataset(train_rows[: args.batch_size * 4], tokenizer, args.model_id)
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear",
                             bias="none", task_type="CAUSAL_LM")
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=dataset, peft_config=peft_config,
        args=SFTConfig(output_dir=tempfile.mkdtemp(), per_device_train_batch_size=args.batch_size,
                       max_length=ts.MAX_LENGTH, completion_only_loss=True, bf16=True,
                       report_to="none", gradient_checkpointing=False),
    )
    model = trainer.model
    # Give LoRA B non-zero values so the adapter actually changes the output.
    torch.manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 1e-3)
    model.train()  # dropout is 0, so train mode is deterministic
    batch = next(iter(trainer.get_train_dataloader()))
    batch = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in batch.items()}
    scored = int((batch["labels"][:, 1:] != -100).sum())

    def run(fn, num_items):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        loss = fn(trainer, model, dict(batch), num_items_in_batch=num_items)
        loss.backward()
        torch.cuda.synchronize()
        grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
        return loss.item(), grads, (torch.cuda.max_memory_allocated() - base) / 2**30

    report = {"model": args.model_id, "batch_size": args.batch_size,
              "sequence_length": int(batch["input_ids"].shape[1]), "scored_tokens": scored,
              "model_accepts_loss_kwargs": trainer.model_accepts_loss_kwargs, "cases": []}
    ok = True
    for num_items in (None, torch.tensor(scored, device=model.device)):
        stock_loss, stock_grads, stock_mem = run(SFTTrainer.compute_loss, num_items)
        new_loss, new_grads, new_mem = run(ts.AnswerOnlyLogitsTrainer.compute_loss, num_items)
        _, repeat_grads, _ = run(SFTTrainer.compute_loss, num_items)  # run-to-run noise of the stock path
        assert stock_grads.keys() == new_grads.keys() and stock_grads, "different trainable parameters"

        def max_rel(a, b):
            return max(((a[n] - b[n]).norm() / a[n].norm().clamp(min=1e-12)).item() for n in a)

        rel = max_rel(stock_grads, new_grads)
        noise = max_rel(stock_grads, repeat_grads)
        cosine = torch.nn.functional.cosine_similarity(
            torch.cat([g.flatten() for g in stock_grads.values()]),
            torch.cat([g.flatten() for g in new_grads.values()]), dim=0).item()
        loss_rel = abs(new_loss - stock_loss) / abs(stock_loss)
        case_ok = loss_rel < 2e-3 and rel < 3e-2 and cosine > 0.999
        ok &= case_ok
        report["cases"].append({"num_items_in_batch": None if num_items is None else scored,
                                "stock_loss": stock_loss, "answer_only_loss": new_loss,
                                "loss_relative_difference": loss_rel,
                                "max_relative_grad_difference": rel,
                                "stock_vs_stock_max_relative_grad_difference": noise,
                                "overall_grad_cosine": cosine,
                                "stock_extra_peak_gib": stock_mem, "answer_only_extra_peak_gib": new_mem,
                                "ok": case_ok})
    report["ok"] = ok
    print(json.dumps(report, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
