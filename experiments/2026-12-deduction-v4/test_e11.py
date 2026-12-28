"""CPU-only E11 regression tests. Run with the LFM3 environment."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES="-1", ACCELERATE_USE_CPU="true", HF_HUB_OFFLINE="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import run_experiments as queue
from e11_sweep import RATES, select

sys.path.insert(0, str(queue.ROOT))


class SweepTests(unittest.TestCase):
    def test_schedule(self):
        for smoke in (True, False):
            cfg = queue.Config(smoke, 1, dry_run=True)
            jobs = {j.id: j for j in queue.build_jobs(cfg)}
            self.assertEqual(len(jobs), 33 if smoke else 36)
            self.assertEqual(jobs["E11-lfm3-v4think"].deps, ["E11-select"])
            settings = {"batch_size": 8, "gradient_checkpointing": True}
            with patch.object(queue, "probe_settings", return_value=settings), \
                 patch.object(queue, "python_for", return_value="python"), \
                 patch.object(queue, "read", return_value={"winner": "E11c"}):
                for name, rate in RATES.items():
                    args = jobs[name].argv()
                    self.assertEqual(args[args.index("--max-steps")+1], str(cfg.steps))
                    self.assertEqual(args[args.index("--pause-at-step")+1], str(cfg.curve_every))
                    self.assertEqual(float(args[args.index("--learning-rate")+1]), rate)
                    ev = jobs[name+".validation"].argv()
                    self.assertIn("validation-v4mix", ev[ev.index("--dataset")+1])
                    self.assertEqual(jobs[name+".validation"].deps, [name])
                args = jobs["E11-lfm3-v4think"].argv()
                self.assertEqual(float(args[args.index("--learning-rate")+1]), 4e-4)
                self.assertNotIn("--pause-at-step", args)
                self.assertEqual(Path(args[args.index("--resume-from")+1]),
                                 cfg.ckpt / "E11c" / f"checkpoint-{cfg.curve_every}")

    def test_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val = root / "val.jsonl"
            def write(path, obj):
                path.write_text(json.dumps(obj), encoding="utf-8")
            write(val, dict(id="x", puzzle="p", target_rule="hidden_single", split="validation",
                            answer_format="v4think"))
            for name, lr in RATES.items():
                cp = root / name / "checkpoint-3"
                cp.mkdir(parents=True)
                write(cp / "trainer_state.json", dict(global_step=3, max_steps=6))
                config = dict(learning_rate=lr, pause_at_step=3, max_steps=6, lr_scheduler="cosine",
                              warmup_steps=0, batch_size=2, gradient_accumulation=16, seed=42)
                write(cp.parent / "pilot.json", dict(configuration=config, training=dict(global_step=3),
                      dataset_fingerprint="fp", model_revision="rev", model="model", log_history=[],
                      validation=dict(step=3, eval_loss=0.1)))
                overall = dict(count=1, sound_deduction_rate=1, evidence_correct_rate=1)
                write(root / f"{name}.validation.metrics.json", dict(overall=overall, by_rule={"hidden_single":overall},
                      adapter=str(cp), dataset=str(val), dataset_sha256=hashlib.sha256(b"x|p|hidden_single\n").hexdigest(),
                      answer_format="v4think", model_revision="rev", model_id="model"))
            def winner():
                return select(root, root, val, 6, 3, 1)["winner"]
            self.assertEqual(winner(), "E11b")
            b = root / "E11b" / "pilot.json"
            write(b, json.loads(b.read_text()) | {"log_history": [{"grad_norm": float("inf")}]})
            self.assertEqual(winner(), "E11a")
            a = root / "E11a.validation.metrics.json"
            data = json.loads(a.read_text())
            data["by_rule"]["hidden_single"]["sound_deduction_rate"] = 0
            write(a, data)
            self.assertEqual(winner(), "E11c")
            write(a, data | {"dataset_sha256":"wrong"})
            with self.assertRaises(ValueError):
                winner()

    def test_cpu_resume(self):
        # Exercise the actual Transformers + PEFT checkpoint format, with a tiny
        # random CPU model. No Liquid/Qwen weights or model downloads.
        import torch
        from peft import get_peft_model, LoraConfig, get_peft_model_state_dict
        from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
        from train_sudoku import PauseAtStep, resume_path
        torch.set_num_threads(1)
        data = [dict(input_ids=[1, 2, i, 4], labels=[1, 2, i, 4]) for i in range(3, 15)]
        def fit(out, pause=False, resume=None):
            torch.manual_seed(42)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, num_hidden_layers=1,
                                                num_attention_heads=2, intermediate_size=32))
            # setup_vast.sh removes the optional torchao extension on the rental.
            # Keep any local incompatible copy untouched during this CPU test.
            with patch("peft.tuners.lora.torchao.is_torchao_available", return_value=False):
                model = get_peft_model(model, LoraConfig(r=2, task_type="CAUSAL_LM",
                                       target_modules=["q_proj"], lora_dropout=0.05))
            args = TrainingArguments(output_dir=str(out), use_cpu=True, report_to="none",
                per_device_train_batch_size=2, max_steps=6, learning_rate=2e-4, lr_scheduler_type="cosine",
                warmup_steps=1, save_steps=3, logging_steps=1, disable_tqdm=True, label_names=["labels"],
                eval_strategy="steps", eval_steps=3)
            trainer = Trainer(model=model, args=args, train_dataset=data, eval_dataset=data,
                              callbacks=[PauseAtStep(3)] if pause else [])
            trainer.train(resume_from_checkpoint=str(resume) if resume else None)
            self.assertEqual(trainer.state.global_step, 3 if pause else 6)
            return get_peft_model_state_dict(model)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit(root/"pilot", pause=True)
            cp = resume_path(root/"winner", True, root/"pilot"/"checkpoint-3")
            state = json.loads((cp/"trainer_state.json").read_text())
            self.assertEqual(state["max_steps"], 6)
            self.assertTrue(any("eval_loss" in row for row in state["log_history"]))
            actual = fit(root/"winner", resume=cp)
            expected = fit(root/"control")
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            (root/"winner"/"checkpoint-7").mkdir()
            self.assertEqual(resume_path(root/"winner", True, cp), root/"winner"/"checkpoint-6")


if __name__ == "__main__":
    unittest.main()
