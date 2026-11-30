import os
import sys

# before anything imports torch (torch reads it at import time), as env.sh does for real runs
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PHASE2, "src"))
sys.path.insert(0, os.path.join(PHASE2, "scripts"))
