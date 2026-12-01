#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Create a clean deployable zip of Starfarm — run this ON YOUR LAPTOP.
#
#   ./deploy/make-package.sh                    # writes ../starfarm-deploy.zip
#   ./deploy/make-package.sh -o /tmp/farm.zip
#
# The archive is built from git (so .gitignore is honoured: no .env, no .venv, no
# research/models/*/, no data) and gets deploy/ added even if it is not committed yet.
# Size is ~60 MB, almost all of it research/ (Battambang data, benchmarks).
# ---------------------------------------------------------------------------
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(cd "$ROOT/.." && pwd)/starfarm-deploy.zip"
SUBDIR="starfarm"

while [ $# -gt 0 ]; do
  case "$1" in
    -o|--output) OUT="${2:?--output needs a path}"; shift 2 ;;
    -h|--help)   sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

have git || { echo "git is required to build a clean archive." >&2; exit 1; }
cd "$ROOT"

say "Checking the working tree"
if [ -n "$(git status --porcelain)" ]; then
  echo "    Uncommitted changes present (that is fine — they are included):"
  git status --short | sed 's/^/      /'
else
  echo "    clean"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

say "Exporting tracked files at HEAD"
# git archive honours .gitignore, so secrets and build output never enter the zip.
git archive --format=tar --prefix="$SUBDIR/" HEAD | tar -x -C "$TMP"

say "Adding working-tree changes and files that are not committed yet"
# Anything modified/new and not ignored is layered on top of the HEAD export. `git
# ls-files -co --exclude-standard` = tracked-but-modified + untracked-but-not-ignored.
while IFS= read -r -d '' f; do
  [ -e "$ROOT/$f" ] || continue          # deleted in the working tree: keep it out
  mkdir -p "$TMP/$SUBDIR/$(dirname "$f")"
  cp -p "$ROOT/$f" "$TMP/$SUBDIR/$f"
done < <(git ls-files -z -co --exclude-standard)

say "Verifying the archive"
( cd "$TMP/$SUBDIR"
  missing=0
  for f in deploy/setup-vps.sh docker-compose.yml docker-compose.prod.yml Dockerfile \
           pyproject.toml uv.lock main.py src agrisignal \
           research/sample_data_en.csv research/download_models.py \
           research/models/tfidf_verify.joblib research/models/verify_classifier.joblib; do
    [ -e "$f" ] || { echo "    MISSING $f"; missing=1; }
  done
  [ -e .env ] && { echo "    REFUSING: .env is in the archive"; missing=1; }
  [ -e research/models/bge-small-en-v1.5 ] && \
    echo "    note: research/models/bge-small-en-v1.5 is included (not needed; the image downloads it)"
  [ "$missing" -eq 0 ] || exit 1
  echo "    all required files present, no .env"
)

# Normalise permissions. The project may sit on a filesystem that reports 0777 for every
# file (NTFS/exFAT, some FUSE mounts). Storing that in the zip would leave every file on
# the VPS world-writable, so set sane modes instead: 644 for data, 755 for scripts.
say "Normalising permissions"
( cd "$TMP/$SUBDIR"
  find . -type d -exec chmod 755 {} +
  find . -type f -exec chmod 644 {} +
  find . -type f -name '*.sh' -exec chmod 755 {} +
  find . -type f -name '*.command' -exec chmod 755 {} +
  echo "    directories 755, files 644, scripts 755"
)

say "Compressing"
have zip || { echo "zip is required (apt install zip / brew install zip)." >&2; exit 1; }
rm -f "$OUT"
( cd "$TMP" && zip -qr -9 "$OUT" "$SUBDIR" )

SIZE="$(du -h "$OUT" | cut -f1)"
cat <<MSG

  Archive: $OUT  ($SIZE)

  On the VPS (as root):
      apt-get update && apt-get install -y unzip
      unzip ${OUT##*/}
      cd $SUBDIR
      sudo ./deploy/setup-vps.sh                 # https://<public-ip>.sslip.io
      sudo ./deploy/setup-vps.sh --duckdns name:TOKEN   # or a stable DuckDNS name

  The archive contains no .env: setup-vps.sh generates fresh secrets on the VPS.
MSG
