"""Merge a LoRA adapter into fp16 weights and (optionally) quantize.

The merge step always runs and is the deliverable: a self-contained fp16
model directory that ``eval_sql.py`` and the FastAPI server can load
directly. Quantization to AWQ or GGUF is deliberately explicit -- both
need extra tooling that is not a core dependency:

  * AWQ: ``pip install autoawq`` (GPU recommended), then
    ``--quantize awq``.
  * GGUF: a local llama.cpp checkout (for ``convert_hf_to_gguf.py``),
    passed as ``--llama-cpp-dir``.

If the tooling is missing the script exits with instructions instead of
silently producing nothing. The merged fp16 directory is saved first, so
a failed quantization step never loses the merge.

Usage:
    python -m sqlpilot.training.merge_and_quant \
        --base Qwen/Qwen2.5-Coder-3B-Instruct --adapter outputs/sft-t4 \
        --output-dir outputs/merged-sft-fp16 --quantize gguf \
        --llama-cpp-dir ~/llama.cpp
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def merge_adapter(base_model: str, adapter: str | None, output_dir: str | Path) -> Path:
    """Merge LoRA adapter (if any) into fp16 base weights and save."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from sqlpilot.training.common import load_tokenizer

    out = Path(output_dir)
    print(f"[sqlpilot] loading base {base_model} in fp16")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if adapter:
        print(f"[sqlpilot] merging adapter {adapter}")
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    load_tokenizer(base_model).save_pretrained(out)
    manifest = {
        "base_model": base_model,
        "adapter": adapter,
        "merged_dir": str(out),
        "dtype": "float16",
    }
    with open(out / "merge_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[sqlpilot] merged model saved to {out}")
    return out


def quantize_awq(merged_dir: Path, output_dir: Path) -> Path:
    """Quantize a merged checkpoint to AWQ via AutoAWQ (optional dep)."""
    try:
        from awq import AutoAWQForCausalLM
    except ImportError as exc:
        raise SystemExit(
            "AWQ quantization needs AutoAWQ: `pip install autoawq` "
            "(run on the GPU machine). The merged fp16 model was already saved."
        ) from exc
    from transformers import AutoTokenizer

    model = AutoAWQForCausalLM.from_pretrained(str(merged_dir), device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(str(merged_dir))
    quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4}
    model.quantize(tokenizer, quant_config=quant_config)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(output_dir), safetensors=True)
    print(f"[sqlpilot] AWQ model saved to {output_dir}")
    return output_dir


def quantize_gguf(
    merged_dir: Path,
    output_gguf: Path,
    llama_cpp_dir: str | Path,
    outtype: str = "Q4_K_M",
) -> Path:
    """Convert a merged checkpoint to GGUF via llama.cpp's converter."""
    script = Path(llama_cpp_dir) / "convert_hf_to_gguf.py"
    if not script.exists():
        raise SystemExit(
            f"GGUF conversion needs llama.cpp's convert_hf_to_gguf.py at {script}. "
            "Clone https://github.com/ggml-org/llama.cpp and pass --llama-cpp-dir. "
            "The merged fp16 model was already saved."
        )
    output_gguf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script),
        str(merged_dir),
        "--outfile",
        str(output_gguf),
        "--outtype",
        outtype,
    ]
    print(f"[sqlpilot] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"[sqlpilot] GGUF saved to {output_gguf}")
    return output_gguf


def merge_and_quant(
    base_model: str,
    adapter: str | None,
    output_dir: str | Path,
    quantize: str = "none",
    llama_cpp_dir: str | Path | None = None,
    gguf_outtype: str = "Q4_K_M",
) -> dict[str, Any]:
    merged = merge_adapter(base_model, adapter, output_dir)
    result: dict[str, Any] = {"merged_dir": str(merged)}
    if quantize == "awq":
        result["awq_dir"] = str(quantize_awq(merged, Path(str(output_dir) + "-awq")))
    elif quantize == "gguf":
        if llama_cpp_dir is None:
            raise SystemExit("--quantize gguf requires --llama-cpp-dir")
        gguf_path = Path(str(output_dir) + ".gguf")
        result["gguf_path"] = str(
            quantize_gguf(merged, gguf_path, llama_cpp_dir, outtype=gguf_outtype)
        )
    elif quantize != "none":
        raise ValueError(f"Unknown quantize mode: {quantize}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="Base model id or path")
    parser.add_argument(
        "--adapter", default=None, help="LoRA adapter dir (omit to just re-save base)"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--quantize", choices=["none", "awq", "gguf"], default="none")
    parser.add_argument("--llama-cpp-dir", default=None)
    parser.add_argument("--gguf-outtype", default="Q4_K_M")
    args = parser.parse_args(argv)
    result = merge_and_quant(
        base_model=args.base,
        adapter=args.adapter,
        output_dir=args.output_dir,
        quantize=args.quantize,
        llama_cpp_dir=args.llama_cpp_dir,
        gguf_outtype=args.gguf_outtype,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
