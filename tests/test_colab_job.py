import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from federfine.colab.colab_job import package, run


class ColabTests(unittest.TestCase):
    def test_only_training_fields_leave_checkout(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.jsonl"
            source.write_text('{"raw":"oh hi","target":"Hi!","other":"omitted"}\n')
            archive = Path(tmp) / "input.zip"
            package(source, archive)
            with ZipFile(archive) as data:
                self.assertEqual(
                    set(data.namelist()),
                    {
                        "federfine/training/train.py",
                        "federfine/colab/remote_train.py",
                        "examples.jsonl",
                        "meaning.jsonl",
                        "federfine/evaluation/benchmark.py",
                        "pairs.jsonl",
                    },
                )
                self.assertEqual(
                    json.loads(data.read("pairs.jsonl")),
                    {"raw": "oh hi", "target": "Hi!", "terms": []},
                )

    @patch("builtins.print")
    @patch("federfine.colab.colab_job.subprocess.check_output", return_value="usage")
    @patch("federfine.colab.colab_job.subprocess.run")
    def test_stop_own_session_on_error(self, cli, usage, _):
        from contextlib import chdir

        with (
            TemporaryDirectory() as tmp,
            chdir(tmp),
            patch("federfine.colab.colab_job.package"),
        ):
            cli.side_effect = [None, None, TimeoutError(), None]
            with self.assertRaises(TimeoutError):
                run(Path("pairs.jsonl"), smoke=True)
            name = cli.call_args_list[0].args[0][3]
            self.assertEqual(cli.call_args.args[0], ["colab", "stop", "-s", name])
            self.assertEqual(usage.call_count, 3)

    def test_isolated_worker_imports(self):
        import subprocess
        import sys

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "sample.jsonl"
            source.write_text('{"raw":"nearly done","target":"Nearly done."}\n')
            archive = folder / "input.zip"
            package(source, archive)
            with ZipFile(archive) as data:
                data.extractall(folder)
            for module in (
                "federfine.training.train",
                "federfine.evaluation.benchmark",
            ):
                subprocess.run(
                    [sys.executable, "-S", "-m", module, "--help"],
                    cwd=folder,
                    env={},
                    check=True,
                    capture_output=True,
                )


class FullCheckpointTests(unittest.TestCase):
    def test_verifies_parts_before_installing(self):
        from hashlib import sha256
        from federfine.colab.colab_job import retrieve_weights

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoint").mkdir()
            parts = [b"first", b"second"]
            hashes = [sha256(p).hexdigest() for p in parts]

            def transfer(command, flag, session, remote, destination):
                if remote.endswith(".json"):
                    Path(destination).write_text(json.dumps(hashes))
                else:
                    Path(destination).write_bytes(parts[int(remote.split("-")[-1])])

            retrieve_weights(transfer, "test", root)
            path = root / "checkpoint/model.safetensors"
            self.assertEqual(path.read_bytes(), b"firstsecond")
            parts[0] = b"corrupted"
            with self.assertRaisesRegex(ValueError, "checksum"):
                retrieve_weights(transfer, "test", root)
            self.assertEqual(path.read_bytes(), b"firstsecond")


class PublicAPITests(unittest.TestCase):
    @patch("federfine.colab.public_api.time.sleep")
    def test_selects_eligible_gpu_and_polls_v1(self, sleep):
        from unittest.mock import Mock
        from federfine.colab.public_api import allocate

        session = Mock()
        key = {"accelerator": "L4", "variant": "VARIANT_GPU", "shape": "SHAPE_STANDARD"}
        session.request.side_effect = [
            Mock(status_code=200, **{"json.return_value": data})
            for data in [
                {"runtimeSpecs": [{"eligible": True, "key": key}]},
                {"name": "operations/example"},
                {"done": True, "response": {"name": "runtimes/example"}},
            ]
        ]
        self.assertEqual(
            allocate(session, "project", "example", "L4"), "runtimes/example"
        )
        calls = session.request.call_args_list
        self.assertEqual(calls[1].kwargs["json"], {"runtimeSpec": key})
        self.assertTrue(calls[2].args[1].endswith("/v1/operations/example"))
