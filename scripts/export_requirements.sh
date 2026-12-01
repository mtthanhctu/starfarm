#!/usr/bin/env bash
# Regenerate requirements*.txt (for plain-pip users) from uv.lock. Run after `uv lock`.
set -euo pipefail
cd "$(dirname "$0")/.."
HDR='# Starfarm - pinned dependencies for plain pip, generated from uv.lock by
# scripts/export_requirements.sh (do not edit by hand).
# Recommended instead: ./start_demo.sh  or  uv sync  (see README).
#
#   python3 -m venv .venv && source .venv/bin/activate     # Python 3.11 - 3.14
#   pip install -r requirements.txt
#   python src/cli.py demo
#
# Core + llm + translate + embeddings + research. NER: pip install -r requirements-ner.txt
# NEVER "pip install bson": the bson module comes with pymongo; the PyPI "bson" package breaks it.'
{ echo "$HDR"; uv export --frozen --no-dev --no-emit-project --no-hashes \
    --extra llm --extra translate --extra research | grep -vE '^\s*#|^$'; } > requirements.txt
uv export --frozen --no-dev --no-emit-project --no-hashes --extra ner | grep -vE '^\s*#|^$' > /tmp/_ner_all.txt
python3 - <<'PY'
name = lambda l: l.split("==")[0].split(" @")[0].split(";")[0].strip().lower()
base = {name(l) for l in open("requirements.txt") if l.strip() and not l.startswith("#")}
extra = [l.rstrip("\n") for l in open("/tmp/_ner_all.txt") if name(l) not in base]
open("requirements-ner.txt", "w").write(
    "# Optional GLiNER2 NER (PyTorch, ~2 GB). Install AFTER requirements.txt:\n"
    "#   pip install -r requirements-ner.txt\n" + "\n".join(extra) + "\n")
PY
rm -f /tmp/_ner_all.txt
echo "requirements.txt: $(grep -vc '^#' requirements.txt) pins; requirements-ner.txt: $(grep -vc '^#' requirements-ner.txt) pins"
