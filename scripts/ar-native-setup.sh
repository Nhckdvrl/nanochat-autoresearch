#!/usr/bin/env bash
# Native setup (no Docker) of the pinned baseline, environment, data and tokenizer, for GPU hosts without Docker.
# It builds the same things as docker/Dockerfile.nanochat-autoresearch and the task image:
#   <prefix>/baseline   karpathy/autoresearch at the pinned commit + the baseline patch (both SHA-256 checked)
#   <prefix>/venv       the upstream uv.lock environment (uv sync --frozen) on uv's own CPython 3.10.20
#   data and tokenizer  in $HOME/.cache/autoresearch (where prepare.py looks), checked against manifests/
# usage: scripts/ar-native-setup.sh <prefix>          (it can be run again, also after an interruption)
# Then (one GPU, nothing else on it), from the repository root, with ~/ar as the prefix (see README.md, "Without Docker"):
#   cp -r ~/ar/baseline ~/ar/tree
#   python3 tasks/nanochat-autoresearch-300s/tests/evaluate.py --contract tasks/nanochat-autoresearch-300s/tests/contract.json \
#     --candidate ~/ar/tree/train.py --workspace ~/ar/tree --baseline-dir ~/ar/baseline --python ~/ar/venv/bin/python \
#     --data-dir ~/.cache/autoresearch --manifests manifests --workdir ~/ar/work --output-dir ~/ar/results --gpu 0
set -euo pipefail
PREFIX=${1:?usage: ar-native-setup.sh <prefix>}
REPO=$(cd "$(dirname "$0")/.." && pwd)
COMMIT=228791fb499afffb54b46200aca536f79142f117
PATCH_SHA=15dda8c1bb85f4667071130f52cc19279d1052ac874b965010cded9e07d27842
TRAIN_SHA=5cf66b03f21291704b0d626c385be2403bf56968337266fef274b6c41efc0705
PREPARE_SHA=4f2ba9cbb8ba8c4a3d35be405a913e2f3be3af9aea103ed52ef7b2a662058150
command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)" >&2; exit 2; }
export UV_PYTHON_PREFERENCE=only-managed UV_PYTHON=3.10.20
mkdir -p "$PREFIX"
PREFIX=$(cd "$PREFIX" && pwd)
echo "$PATCH_SHA  $REPO/patches/autoresearch-228791f-to-baseline.patch" | sha256sum -c -
if [ ! -f "$PREFIX/baseline/train.py" ]; then
  rm -rf "$PREFIX/src" && git init -q "$PREFIX/src"
  git -C "$PREFIX/src" fetch -q --depth 1 https://github.com/karpathy/autoresearch.git "$COMMIT"
  git -C "$PREFIX/src" checkout -q FETCH_HEAD
  ( cd "$PREFIX/src" && patch -p1 -s < "$REPO/patches/autoresearch-228791f-to-baseline.patch" )
  rm -rf "$PREFIX/baseline.tmp" "$PREFIX/baseline" && mkdir "$PREFIX/baseline.tmp"
  ( cd "$PREFIX/src" && cp .python-version train.py prepare.py pyproject.toml uv.lock README.md "$PREFIX/baseline.tmp/" )
  mv "$PREFIX/baseline.tmp" "$PREFIX/baseline"  # all six files or none: an interrupted copy is redone
  rm -rf "$PREFIX/src"
fi
echo "$TRAIN_SHA  $PREFIX/baseline/train.py" | sha256sum -c -
echo "$PREPARE_SHA  $PREFIX/baseline/prepare.py" | sha256sum -c -
( cd "$PREFIX/baseline" && UV_PROJECT_ENVIRONMENT="$PREFIX/venv" uv sync --frozen )
"$PREFIX/venv/bin/python" -c "import sys, torch; assert sys.version.split()[0] == '3.10.20', sys.version; print(sys.version.split()[0], 'torch', torch.__version__)"
# The environment's bytecode, compiled once as the image does: the evaluator's runs cannot write into the environment
# (Landlock), and without it every run would compile torch's sources again at start, which costs training steps.
"$PREFIX/venv/bin/python" -m compileall -q -j 0 "$PREFIX/venv/lib" \
  "$("$PREFIX/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["stdlib"])')" > /dev/null || true
PATH="$PREFIX/venv/bin:$PATH" AR_MANIFESTS="$REPO/manifests" AR_PREPARE_DIR="$PREFIX/baseline" \
  bash "$REPO/scripts/ar-prepare-data.sh"
echo "ar-native-setup: baseline and environment under $PREFIX, data and tokenizer in $HOME/.cache/autoresearch"
