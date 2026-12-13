import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from federfine.training.train import encode, load_pairs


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


class PrecisionTests(unittest.TestCase):
    def test_native_bf16_only(self):
        from federfine.training.train import base_dtype

        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = False
        self.assertIs(base_dtype(torch), torch.float32)
        torch.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        torch.cuda.is_bf16_supported.return_value = True
        self.assertIs(base_dtype(torch), torch.bfloat16)
        torch.cuda.is_available.return_value = False
        self.assertIs(base_dtype(torch), torch.float32)

    def test_full_amp_dtype(self):
        from federfine.training.train import full_amp_dtype

        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = False
        self.assertIs(full_amp_dtype(torch), torch.float16)
        torch.cuda.is_bf16_supported.return_value = True
        self.assertIs(full_amp_dtype(torch), torch.bfloat16)
        torch.cuda.is_available.return_value = False
        self.assertIsNone(full_amp_dtype(torch))


class MicrobatchTests(unittest.TestCase):
    def test_loss_weights_count_only_supervised_tokens(self):
        from federfine.training.train import chunks

        batch = [([1, 2, 3], [-100, 2, 3]), ([4, 5], [-100, 5]), ([6, 7], [-100, 7])]
        self.assertEqual(list(chunks(batch, 2)), [(batch[:2], 0.75), (batch[2:], 0.25)])
        self.assertEqual(list(chunks(batch, 4)), [(batch, 1.0)])
