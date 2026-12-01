"""AgriSignal — rule-based agricultural innovation-signal engine (v3.5).

Vendored from AgriSignal STARFARM v3.5 and packaged for the Starfarm platform.
The engine is pure Python (pandas / numpy / scikit-learn); transformer
embeddings are optional (``transformer_backend``: ONNX Runtime or NumPy).

Main entry points::

    from agrisignal.agri_signal_engine import Settings, mine
    from agrisignal.evaluation import gold_template, evaluate_document_gold
"""
from pathlib import Path

__version__ = "3.5"

LEXICON_DIR = Path(__file__).resolve().parent / "lexicons"
