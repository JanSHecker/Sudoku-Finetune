import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import evaluate_sudoku
import openrouter_client as client
from test_sudoku_eval import PUZZLE, SOLUTION


MODEL = {
    "id": "openai/gpt-6-luna",
    "pricing": {"prompt": "0.0000001", "completion": "0.0000005"},
    "supported_parameters": ["max_tokens", "reasoning"],
}
CONFIG = {
    "api_key": "secret-test-key",
    "model": MODEL["id"],
    "base_url": "https://openrouter.ai/api/v1",
    "site_url": "",
    "app_name": "Sudoku test",
    "max_tokens": 8192,
    "reasoning_effort": "medium",
    "temperature": 0,
    "timeout": 180,
    "max_retries": 1,
    "request_delay": 0,
}


def response(body):
    mock = unittest.mock.MagicMock()
    mock.__enter__.return_value.read.return_value = json.dumps(body).encode()
    return mock


class OpenRouterClientTests(unittest.TestCase):
    def test_plain_text_request_only_sends_supported_parameters(self):
        messages = evaluate_sudoku.prompt_messages(PUZZLE, evaluate_sudoku.DIRECT_SYSTEM_PROMPT)
        body = client.request_body(messages, CONFIG, MODEL)
        self.assertEqual(body["messages"], messages)
        self.assertEqual(body["max_tokens"], 8192)
        self.assertEqual(body["reasoning"], {"effort": "medium", "exclude": True})
        self.assertNotIn("response_format", body)
        self.assertNotIn("temperature", body)
        mercury = {**MODEL, "supported_parameters": ["max_tokens", "reasoning", "temperature"]}
        self.assertEqual(client.request_body(messages, CONFIG, mercury)["temperature"], 0)

    def test_cost_includes_reasoning_allowance(self):
        cost = client.estimate_cost(MODEL, 100, 200, 2048, 8192)
        self.assertAlmostEqual(cost["estimated_cost_usd"], 0.1044)
        self.assertAlmostEqual(cost["cost_at_output_cap_usd"], 0.4116)

    def test_env_does_not_override_existing_values(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OPENROUTER_MODEL": "existing"}, clear=True):
            path = Path(directory) / ".env"
            path.write_text('# comment\nOPENROUTER_MODEL=other\nOPENROUTER_API_KEY="test"\n', encoding="utf-8")
            client.load_env(path)
            self.assertEqual(os.environ["OPENROUTER_MODEL"], "existing")
            self.assertEqual(os.environ["OPENROUTER_API_KEY"], "test")
            self.assertEqual(client.config_from_env(MODEL["id"], 1024, "low")["max_tokens"], 1024)

    def test_generate_preserves_text_and_usage_without_secrets(self):
        usage = {"prompt_tokens": 150, "completion_tokens": 1800, "cost": 0.000915}
        body = {"id": "test", "model": MODEL["id"], "usage": usage, "choices": [{"message": {"content": SOLUTION}, "finish_reason": "stop"}]}
        with patch.object(client, "urlopen", return_value=response(body)) as call:
            result = client.generate([], CONFIG, MODEL)
        self.assertEqual(result["generated_text"], SOLUTION)
        self.assertEqual(result["usage"], usage)
        self.assertNotIn(CONFIG["api_key"], json.dumps(result))
        payload = json.loads(call.call_args.args[0].data)
        self.assertNotIn("response_format", payload)

    def test_text_content_parts_are_supported(self):
        body = {"choices": [{"message": {"content": [{"type": "text", "text": SOLUTION}]}, "finish_reason": "stop"}]}
        with patch.object(client, "urlopen", return_value=response(body)):
            self.assertEqual(client.generate([], CONFIG, MODEL)["generated_text"], SOLUTION)

    def test_empty_truncated_answer_is_saved_not_retried(self):
        body = {"usage": {"completion_tokens": 8192}, "choices": [{"message": {"content": None}, "finish_reason": "length"}]}
        with patch.object(client, "urlopen", return_value=response(body)) as call:
            result = client.generate([], CONFIG, MODEL)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(result["finish_reason"], "length")
        self.assertFalse(evaluate_sudoku.score_prediction(PUZZLE, SOLUTION, result["generated_text"])["parseable"])

    def test_rate_limit_retries_but_auth_errors_do_not(self):
        body = {"choices": [{"message": {"content": SOLUTION}}]}
        limited = HTTPError("url", 429, "rate limited", {"Retry-After": "1"}, io.BytesIO())
        with patch.object(client, "urlopen", side_effect=[limited, response(body)]) as call, patch.object(client.time, "sleep"):
            self.assertEqual(client.generate([], CONFIG, MODEL)["generated_text"], SOLUTION)
            self.assertEqual(call.call_count, 2)
        auth = HTTPError("url", 401, "unauthorized", {}, io.BytesIO())
        with patch.object(client, "urlopen", side_effect=auth) as call:
            with self.assertRaisesRegex(RuntimeError, "401"):
                client.generate([], CONFIG, MODEL)
            self.assertEqual(call.call_count, 1)

    def test_network_failure_is_not_automatically_rebilled(self):
        with patch.object(client, "urlopen", side_effect=URLError("timeout")) as call:
            with self.assertRaises(URLError):
                client.generate([], CONFIG, MODEL)
            self.assertEqual(call.call_count, 1)

    def test_usage_missing_cost_is_not_reported_as_free(self):
        self.assertIsNone(client.summarize_usage([{"usage": {"completion_tokens": 99}}])["reported_cost_usd"])
        result = client.summarize_usage([{"usage": {"prompt_tokens": 150, "completion_tokens": 1800, "completion_tokens_details": {"reasoning_tokens": 1700}, "cost": 0.001}}])
        self.assertEqual(result["reasoning_tokens"], 1700)
        self.assertEqual(result["completion_tokens"], 1800)
        self.assertEqual(result["reported_cost_usd"], 0.001)


class FullGridOpenRouterTests(unittest.TestCase):
    def dataset(self, directory):
        path = Path(directory) / "dataset.jsonl"
        rows = [{"id": f"{band}-{index}", "band": band, "puzzle": PUZZLE, "solution": SOLUTION, "score": 1000} for band in ("b1", "b2", "b3", "b4") for index in range(4)]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_balanced_subset_is_reproducible_and_spans_all_bands(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.dataset(directory)
            rows = evaluate_sudoku.read_dataset(path, 8, "balanced", 42)
            self.assertEqual(rows, evaluate_sudoku.read_dataset(path, 8, "balanced", 42))
            self.assertEqual({band: sum(row["band"] == band for row in rows) for band in ("b1", "b2", "b3", "b4")}, {band: 2 for band in ("b1", "b2", "b3", "b4")})
            with self.assertRaises(ValueError):
                evaluate_sudoku.read_dataset(path, 0)
            with self.assertRaises(ValueError):
                evaluate_sudoku.read_dataset(path, 17, "balanced")

    def test_estimate_needs_no_key_and_never_calls_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.dataset(directory)
            argv = ["evaluate_sudoku.py", "--provider", "openrouter", "--model-id", MODEL["id"], "--dataset", str(path), "--limit", "8", "--sampling", "balanced", "--estimate-cost"]
            output = io.StringIO()
            with patch("sys.argv", argv), patch.object(client, "load_env"), patch.dict(os.environ, {}, clear=True), patch.object(client, "model_info", return_value=MODEL), patch.object(client, "generate") as generate, patch.object(evaluate_sudoku, "load_base_model") as local, redirect_stdout(output):
                evaluate_sudoku.main()
            generate.assert_not_called()
            local.assert_not_called()
            self.assertEqual(json.loads(output.getvalue())["examples"], 8)

    def test_evaluation_resume_and_configuration_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.dataset(directory)
            predictions = Path(directory) / "predictions.jsonl"
            metrics = Path(directory) / "metrics.json"
            argv = ["evaluate_sudoku.py", "--provider", "openrouter", "--model-id", MODEL["id"], "--dataset", str(path), "--limit", "4", "--sampling", "balanced", "--batch-size", "1", "--predictions", str(predictions), "--metrics", str(metrics)]
            result = {"generated_text": SOLUTION, "raw_output": SOLUTION, "usage": {"cost": 0.001}}
            with patch.object(client, "config_from_env", return_value=CONFIG), patch.object(client, "load_env"), patch.object(client, "model_info", return_value=MODEL), patch.object(client, "generate", return_value=result) as generate, patch.object(evaluate_sudoku, "load_base_model") as local, redirect_stdout(io.StringIO()):
                with patch("sys.argv", argv):
                    evaluate_sudoku.main()
                self.assertEqual(generate.call_count, 4)
                saved = json.loads(metrics.read_text())
                self.assertEqual(saved["overall"]["exact_solution_accuracy"], 1)
                self.assertEqual(saved["usage"]["reported_cost_usd"], 0.004)
                self.assertIsNone(saved["quantization"])
                self.assertNotIn(CONFIG["api_key"], predictions.read_text() + metrics.read_text())
                with patch("sys.argv", argv + ["--resume"]):
                    evaluate_sudoku.main()
                self.assertEqual(generate.call_count, 4)
                with patch("sys.argv", argv + ["--resume", "--prompt", "rules"]):
                    with self.assertRaisesRegex(ValueError, "cannot resume"):
                        evaluate_sudoku.main()
                local.assert_not_called()

    def test_resume_rejects_model_or_decoding_changes(self):
        for key in ("model_id", "generation", "provider", "adapter"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                evaluate_sudoku.validate_resume({"one": {"id": "one", key: "old"}}, {key: "new"})


if __name__ == "__main__":
    unittest.main()
