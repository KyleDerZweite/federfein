from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

LEGACY_TENSOR = "blk.0.ssm_beta_alpha.weight"
REQUIRED_QWEN35_TENSORS = ("blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight")
HEADER_SCAN_BYTES = 16 * 1024 * 1024


def inspect_gguf_tensors(path: Path, max_bytes: int = HEADER_SCAN_BYTES) -> dict:
    """Inspect architecture and blk.0 tensor names in a GGUF header."""
    with path.open("rb") as handle:
        head = handle.read(max_bytes)
    if not head.startswith(b"GGUF"):
        raise ValueError(f"Not a GGUF file: {path}")
    is_qwen35 = b"qwen35" in head[:4096]
    blk0 = sorted(
        {m.decode("ascii") for m in re.findall(rb"blk\.0\.[A-Za-z0-9_.]+", head)}
    )
    has_legacy = LEGACY_TENSOR in blk0
    missing = [t for t in REQUIRED_QWEN35_TENSORS if t not in blk0] if is_qwen35 else []
    ok = not has_legacy and not missing
    return {
        "path": str(path),
        "is_qwen35": is_qwen35,
        "blk0_tensors": blk0,
        "has_legacy_ssm_beta_alpha": has_legacy,
        "missing_required": missing,
        "ok": ok,
    }


def verify_gguf(path: Path) -> dict:
    info = inspect_gguf_tensors(path)
    if info["has_legacy_ssm_beta_alpha"]:
        raise ValueError(
            f"{path} uses fused tensor '{LEGACY_TENSOR}' (bleeding-edge llama.cpp "
            "format) which fails in llama.cpp b11617/b11960 and Ollama. Re-export "
            "from the HF safetensors checkpoint with llama.cpp b11960 "
            "convert_hf_to_gguf.py, or bundle a matching newer llama-server."
        )
    if info["missing_required"]:
        raise ValueError(
            f"{path} is missing required Qwen3.5 tensors: "
            + ", ".join(info["missing_required"])
        )
    return info


def export_q4_k_m(
    hf_dir: Path,
    llama_cpp_dir: Path,
    output: Path,
    quant_type: str = "Q4_K_M",
) -> Path:
    """Convert an HF checkpoint to F16 GGUF, quantize it, and verify tensors."""
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantizer = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not converter.is_file():
        raise FileNotFoundError(f"Missing convert_hf_to_gguf.py at {converter}")
    if not quantizer.is_file():
        raise FileNotFoundError(f"Missing llama-quantize at {quantizer}")
    output.parent.mkdir(parents=True, exist_ok=True)
    f16_path = output.with_name(output.stem + "-f16.gguf")
    subprocess.run(
        [
            sys.executable,
            str(converter),
            str(hf_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        check=True,
    )
    verify_gguf(f16_path)
    subprocess.run(
        [str(quantizer), str(f16_path), str(output), quant_type],
        check=True,
    )
    verify_gguf(output)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify or re-export Qwen3.5 GGUF models for llama.cpp"
    )
    parser.add_argument("--verify", type=Path, help="Verify an existing GGUF file")
    parser.add_argument(
        "--export",
        type=Path,
        help="HF safetensors checkpoint directory to convert and quantize",
    )
    parser.add_argument(
        "--llama-cpp",
        type=Path,
        help="Path to a current llama.cpp checkout (with convert_hf_to_gguf.py)",
    )
    parser.add_argument("--output", type=Path, help="Output quantized GGUF path")
    parser.add_argument("--quant", default="Q4_K_M", help="Quantization type")
    args = parser.parse_args(argv)
    if args.verify:
        info = verify_gguf(args.verify)
        print(f"OK: {info['path']} ({len(info['blk0_tensors'])} blk.0 tensors)")
        return 0
    if args.export:
        if not args.llama_cpp or not args.output:
            parser.error("--export requires --llama-cpp and --output")
        out = export_q4_k_m(args.export, args.llama_cpp, args.output, args.quant)
        print(f"Exported and verified: {out}")
        return 0
    parser.error("Specify --verify or --export")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
