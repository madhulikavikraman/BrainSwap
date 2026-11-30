#!/bin/bash
# One-time login-node setup: check torch, install pinned packages, cache the pinned model, smoke test.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
"$PY" -c "import sys, torch, numpy; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'arch', torch.cuda.get_arch_list(), 'numpy', numpy.__version__)"
"$PY" -m pip install --no-deps --target pylib -r requirements.txt
"$PY" -c "import constants, huggingface_hub; [print(huggingface_hub.snapshot_download(n, revision=r)) for n, r in constants.MODELS.values()]"
sha256sum -c manifests/SHA256SUMS
"$PY" src/make_batch.py p1_1 --smoke
OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 "$PY" src/run.py --configs results/batch_p1_1_smoke/configs.jsonl --task-id 8
echo "setup ok; record the versions printed above"
