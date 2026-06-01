from pathlib import Path
import contextlib
import io
import tempfile
import unittest

from morph.cli import main
from morph.measure import read_jsonl


class CliTest(unittest.TestCase):
    def test_list_backends_marks_optional_backends(self) -> None:
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            exit_code = main(["list-backends"])

        self.assertEqual(exit_code, 0)
        self.assertIn("mlx optional", output.getvalue())
        self.assertIn("torch-cuda optional", output.getvalue())

    def test_run_memory_workload_writes_memory_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "memory.jsonl"

            exit_code = main(
                [
                    "run",
                    "--backend",
                    "numpy",
                    "--workload",
                    "memory",
                    "--size-mb",
                    "1",
                    "--warmup",
                    "0",
                    "--repeat",
                    "1",
                    "--out",
                    str(output),
                ]
            )

            self.assertEqual(exit_code, 0)
            records = read_jsonl(output)
            self.assertEqual(records[0]["case"]["workload"], "memory")
            self.assertGreater(records[0]["gbps"], 0.0)

    def test_run_black_box_omits_backend_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "gemm.jsonl"

            exit_code = main(
                [
                    "run",
                    "--backend",
                    "numpy",
                    "--black-box",
                    "--m",
                    "4",
                    "--n",
                    "4",
                    "--k",
                    "4",
                    "--warmup",
                    "0",
                    "--repeat",
                    "1",
                    "--out",
                    str(output),
                ]
            )

            self.assertEqual(exit_code, 0)
            records = read_jsonl(output)
            self.assertEqual(records[0]["backend"]["metadata"], {})
            self.assertEqual(records[0]["backend"]["device"], "redacted")
            self.assertEqual(records[0]["backend"]["runtime"], "redacted")

    def test_memory_workload_rejects_gemm_preset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "memory.jsonl"

            with self.assertRaisesRegex(ValueError, "not compatible"):
                main(
                    [
                        "run",
                        "--backend",
                        "numpy",
                        "--workload",
                        "memory",
                        "--preset",
                        "boundary",
                        "--out",
                        str(output),
                    ]
                )

    def test_all_workload_rejects_memory_only_preset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "all.jsonl"

            with self.assertRaisesRegex(ValueError, "not compatible"):
                main(
                    [
                        "run",
                        "--backend",
                        "numpy",
                        "--workload",
                        "all",
                        "--preset",
                        "bandwidth",
                        "--out",
                        str(output),
                    ]
                )

    def test_report_writes_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "memory.jsonl"
            report = Path(tmp) / "report.md"
            main(
                [
                    "run",
                    "--backend",
                    "numpy",
                    "--workload",
                    "memory",
                    "--size-mb",
                    "1",
                    "--warmup",
                    "0",
                    "--repeat",
                    "1",
                    "--out",
                    str(result),
                ]
            )

            exit_code = main(["report", str(result), "--out", str(report)])

            self.assertEqual(exit_code, 0)
            self.assertIn("# Morph Report", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
