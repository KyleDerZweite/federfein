import json
import unittest
from unittest.mock import patch

from federfine.evaluation.chat import clean, evaluate


class CleanupTests(unittest.TestCase):
    def test_identity(self):
        with patch("builtins.print"):
            self.assertEqual(
                evaluate(
                    [{"raw": "Hi.", "target": "Hi."}, {"raw": "um hi", "target": "Hi."}]
                ),
                (1, 1),
            )

    @patch("federfine.evaluation.chat.build_opener")
    def test_local_backends(self, opener):
        for llama in (True, False):
            response = opener.return_value.open.return_value.__enter__.return_value
            choice = {
                "message": {"content": "GitHub."},
                "finish_reason" if llama else "done_reason": "stop",
            }
            response.read.return_value = json.dumps(
                {"choices": [choice]} if llama else choice
            )
            self.assertEqual(
                clean("git hub", {"git hub": "GitHub"}, "qwen3.5:0.8b", llama),
                "GitHub.",
            )
            request = opener.return_value.open.call_args.args[0]
            self.assertEqual(
                request.host, "127.0.0.1:8080" if llama else "127.0.0.1:11434"
            )
            payload = json.loads(request.data)
            self.assertIn("GitHub", payload["messages"][0]["content"])
            self.assertEqual(payload["messages"][-1]["content"], "git hub")

    @patch("federfine.evaluation.chat.build_opener")
    def test_truncation(self, opener):
        response = opener.return_value.open.return_value.__enter__.return_value
        response.read.return_value = (
            '{"done_reason":"length","message":{"content":"partial"}}'
        )
        with self.assertRaises(ValueError):
            clean("hello", {}, "local")
