import tempfile
import unittest
from pathlib import Path

from federfine.training.gguf_check import inspect_gguf_tensors, verify_gguf


class GgufCheckTest(unittest.TestCase):
    def test_rejects_legacy_qwen35_ssm_beta_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "legacy.gguf"
            bad.write_bytes(
                b"GGUF\x03\x00\x00\x00general.architecture\x00qwen35\x00"
                b"blk.0.ssm_beta_alpha.weight\x00"
            )
            info = inspect_gguf_tensors(bad)
            self.assertFalse(info["ok"])
            self.assertTrue(info["has_legacy_ssm_beta_alpha"])
            with self.assertRaises(ValueError):
                verify_gguf(bad)

    def test_accepts_split_qwen35_ssm_beta_and_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "fixed.gguf"
            good.write_bytes(
                b"GGUF\x03\x00\x00\x00general.architecture\x00qwen35\x00"
                b"blk.0.ssm_beta.weight\x00blk.0.ssm_alpha.weight\x00"
            )
            info = verify_gguf(good)
            self.assertTrue(info["ok"])
            self.assertEqual(info["missing_required"], [])


if __name__ == "__main__":
    unittest.main()
