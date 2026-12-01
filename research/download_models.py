"""Download the two transformer models used by the v3.5 benchmark into ./models.

    python download_models.py            # both models (~125 MB)
    python download_models.py bge        # only bge-small-en-v1.5 (int8 ONNX, ~34 MB)

Files come from the official Hugging Face repositories. Neither model needs
PyTorch: transformer_backend.py runs them with ONNX Runtime (BGE) or NumPy (MiniLM).
After download, each weight file's SHA-256 is compared with the file used to
produce benchmark_output/, so you can see whether your copy is byte-identical.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = {
    "bge": dict(repo="Xenova/bge-small-en-v1.5", folder="bge-small-en-v1.5",
                files=["config.json", "tokenizer.json", "tokenizer_config.json",
                       "onnx/model_quantized.onnx"],
                weights="onnx/model_quantized.onnx",
                benchmark_sha256="6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
                license="MIT (BAAI/bge-small-en-v1.5; ONNX int8 conversion by Xenova)"),
    "minilm": dict(repo="sentence-transformers/all-MiniLM-L6-v2", folder="all-MiniLM-L6-v2",
                   files=["config.json", "tokenizer.json", "tokenizer_config.json",
                          "sentence_bert_config.json", "1_Pooling/config.json",
                          "model.safetensors"],
                   weights="model.safetensors",
                   benchmark_sha256="53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
                   license="Apache-2.0"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(key: str) -> Path:
    m = MODELS[key]
    root = HERE / "models" / m["folder"]
    for rel in m["files"]:
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{m['repo']}/resolve/main/{rel}"
        print(f"  downloading {url}")
        urllib.request.urlretrieve(url, dest)
    got = sha256(root / m["weights"])
    same = got == m["benchmark_sha256"]
    print(f"{m['folder']}: {m['weights']} sha256 {got[:16]}... "
          f"{'identical to the benchmark file' if same else 'DIFFERS from the benchmark file'}"
          f" · license {m['license']}")
    if not same:
        print("  Results can differ slightly from benchmark_output/. Re-run benchmark_v35.py.")
    return root


if __name__ == "__main__":
    keys = [k for k in sys.argv[1:] if k in MODELS] or list(MODELS)
    for k in keys:
        fetch(k)
