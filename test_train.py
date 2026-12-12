import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from train import encode, load_pairs


class TrainingTests(unittest.TestCase):
    def test_completion_only(self):
        tokenizer = Mock(eos_token_id=9)
        tokenizer.encode.side_effect = [[1, 2], [3]]
        self.assertEqual(
            encode(tokenizer, ("input", "answer")), ([1, 2, 3, 9], [-100, -100, 3, 9])
        )

    def test_mix(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pairs.jsonl"
            path.write_text('{"raw":"hey","target":"Hey."}\n')
            self.assertEqual(len(load_pairs([path, path])), 1)
            path.write_text(
                '{"raw":"hey","target":"Hey."}\n{"raw":"hey","target":"Hello!"}\n'
            )
            with self.assertRaises(ValueError):
                load_pairs([path])

    def test_holdout(self):
        with self.assertRaises(ValueError):
            load_pairs([Path("examples.jsonl")])
