"""Torch-free sentence encoders for local BERT-family model folders (v3.5).

Two backends, chosen automatically from what the folder contains:

* ``onnx``  - ``onnx/model*.onnx`` + ``tokenizer.json``; runs on ONNX Runtime.
* ``numpy`` - ``model.safetensors`` + ``config.json`` + ``tokenizer.json`` of a plain
  BERT encoder (e.g. sentence-transformers/all-MiniLM-L6-v2); a straight NumPy
  implementation of the BERT forward pass.

Neither needs PyTorch, so they run where ``sentence-transformers`` cannot be
installed. Pooling follows ``1_Pooling/config.json`` when present; otherwise CLS
pooling for BGE models and mean pooling for everything else. Output vectors are
L2-normalised.

Requires: numpy, tokenizers; plus onnxruntime (onnx backend) or safetensors
(numpy backend). ``sentence-transformers`` remains the recommended route on a Mac
with PyTorch; this module is for offline or torch-free use and for reproducible
benchmarks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional

import numpy as np


def _pooling_mode(folder: Path) -> str:
    cfg = folder / "1_Pooling" / "config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text(encoding="utf-8"))
        if c.get("pooling_mode_cls_token"):
            return "cls"
        if c.get("pooling_mode_mean_tokens"):
            return "mean"
    name = json.loads((folder / "config.json").read_text(encoding="utf-8")).get(
        "_name_or_path", "") if (folder / "config.json").exists() else ""
    return "cls" if "bge" in (name + folder.name).lower() else "mean"


def _max_len(folder: Path, default: int = 512) -> int:
    for f, key in (("sentence_bert_config.json", "max_seq_length"),
                   ("tokenizer_config.json", "model_max_length")):
        p = folder / f
        if p.exists():
            v = json.loads(p.read_text(encoding="utf-8")).get(key)
            if isinstance(v, (int, float)) and 8 <= v <= 8192:
                return int(v)
    return default


def find_onnx(folder: Path) -> Optional[Path]:
    cands = sorted((folder / "onnx").glob("*.onnx")) + sorted(folder.glob("*.onnx"))
    if not cands:
        return None
    pref = [c for c in cands if c.name == "model.onnx"]
    return pref[0] if pref else cands[0]


def is_local_model(path: str) -> bool:
    p = Path(path)
    return p.is_dir() and (p / "tokenizer.json").exists() and (
        find_onnx(p) is not None or (p / "model.safetensors").exists())


class LocalEncoder:
    """Encode texts with a local BERT-family model folder, without PyTorch."""

    def __init__(self, folder: str, batch_size: int = 32, max_length: Optional[int] = None):
        from tokenizers import Tokenizer
        self.folder = Path(folder)
        if not is_local_model(folder):
            raise FileNotFoundError(f"{folder} has no tokenizer.json plus ONNX or safetensors weights")
        self.pooling = _pooling_mode(self.folder)
        self.max_length = max_length or _max_len(self.folder)
        self.batch_size = batch_size
        self.tok = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        self.tok.enable_truncation(self.max_length)
        self.tok.no_padding()
        onnx_path = find_onnx(self.folder)
        if onnx_path is not None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            self.sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
            self.inputs = {i.name for i in self.sess.get_inputs()}
            self.backend, self.weights_file = "onnx", onnx_path.name
        else:
            from safetensors.numpy import load_file
            self.w = {k: v.astype(np.float32) for k, v in
                      load_file(str(self.folder / "model.safetensors")).items()}
            self.cfg = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
            self.backend, self.weights_file = "numpy", "model.safetensors"

    @property
    def description(self) -> str:
        return f"{self.folder.name} ({self.backend}: {self.weights_file}, {self.pooling} pooling)"

    # ---- NumPy BERT ------------------------------------------------------
    def _ln(self, x, pre):
        mu = x.mean(-1, keepdims=True)
        var = ((x - mu) ** 2).mean(-1, keepdims=True)
        eps = float(self.cfg.get("layer_norm_eps", 1e-12))
        return (x - mu) / np.sqrt(var + eps) * self.w[pre + ".weight"] + self.w[pre + ".bias"]

    def _dense(self, x, pre):
        return x @ self.w[pre + ".weight"].T + self.w[pre + ".bias"]

    def _numpy_forward(self, ids, mask):
        from scipy.special import erf
        w, c = self.w, self.cfg
        p = "" if "embeddings.word_embeddings.weight" in w else "bert."
        B, L = ids.shape
        x = (w[p + "embeddings.word_embeddings.weight"][ids]
             + w[p + "embeddings.position_embeddings.weight"][np.arange(L)][None]
             + w[p + "embeddings.token_type_embeddings.weight"][0][None, None])
        x = self._ln(x, p + "embeddings.LayerNorm")
        H = int(c["num_attention_heads"]); D = x.shape[-1] // H
        bias = (1.0 - mask[:, None, None, :].astype(np.float32)) * -1e9
        for i in range(int(c["num_hidden_layers"])):
            q = f"{p}encoder.layer.{i}."
            def heads(t):
                return t.reshape(B, L, H, D).transpose(0, 2, 1, 3)
            Q = heads(self._dense(x, q + "attention.self.query"))
            K = heads(self._dense(x, q + "attention.self.key"))
            V = heads(self._dense(x, q + "attention.self.value"))
            a = Q @ K.transpose(0, 1, 3, 2) / math.sqrt(D) + bias
            a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
            ctx = (a @ V).transpose(0, 2, 1, 3).reshape(B, L, H * D)
            x = self._ln(x + self._dense(ctx, q + "attention.output.dense"),
                         q + "attention.output.LayerNorm")
            h = self._dense(x, q + "intermediate.dense")
            h = 0.5 * h * (1.0 + erf(h / math.sqrt(2.0)))          # exact GELU
            x = self._ln(x + self._dense(h, q + "output.dense"), q + "output.LayerNorm")
        return x

    # ---- public ------------------------------------------------------------
    def _batch(self, texts: List[str]) -> np.ndarray:
        enc = self.tok.encode_batch(texts)
        L = max(len(e.ids) for e in enc)
        ids = np.zeros((len(enc), L), dtype=np.int64)
        mask = np.zeros((len(enc), L), dtype=np.int64)
        for j, e in enumerate(enc):
            ids[j, :len(e.ids)] = e.ids
            mask[j, :len(e.ids)] = 1
        if self.backend == "onnx":
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            h = self.sess.run(None, feed)[0]
        else:
            h = self._numpy_forward(ids, mask)
        if self.pooling == "cls":
            v = h[:, 0]
        else:
            m = mask[..., None].astype(np.float32)
            v = (h * m).sum(1) / np.maximum(m.sum(1), 1e-9)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    def encode(self, texts, batch_size: Optional[int] = None, **_) -> np.ndarray:
        texts = [str(t) for t in texts]
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        bs = batch_size or self.batch_size
        order = np.argsort([len(t) for t in texts])          # length-sorted batches: less padding
        out = np.zeros((len(texts), 0), dtype=np.float32)
        chunks = []
        for s in range(0, len(texts), bs):
            idx = order[s:s + bs]
            chunks.append((idx, self._batch([texts[i] for i in idx])))
        out = np.zeros((len(texts), chunks[0][1].shape[1]), dtype=np.float32)
        for idx, v in chunks:
            out[idx] = v
        return out
