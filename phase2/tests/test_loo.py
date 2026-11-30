"""The leave-one-out fix (patch_loo.py) is present in train_lowdata.py and actually works."""
import os
import shutil
import subprocess
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

import train_lowdata as TL
from conftest import PHASE2

SRC_FILE = os.path.join(PHASE2, "src", "train_lowdata.py")
PATCH = os.path.join(os.path.dirname(PHASE2), "CSCI-544 Project-27", "brainswap-phase2-code", "patch_loo.py")
PATCH_LINES = [
    "class IndexedDataset(torch.utils.data.Dataset):",
    "IndexedDataset(subset_ds), batch_size=min(batch_size, len(subset_ds)),",
    "tokens, pad_mask, labels, batch_idx = _next_batch()",
    "logits = model(tokens, pad_mask, query_positions=batch_idx.to(device))",
]


def test_patch_lines_present_and_old_call_gone():
    src = open(SRC_FILE).read()
    for line in PATCH_LINES:
        assert src.count(line) == 1, f"missing LOO edit: {line}"
    assert "query_positions=None)" not in src.split("def run_variant")[1], "unpatched training call"


def test_patch_loo_reports_already_patched(tmp_path):
    tmp = tmp_path / "train_lowdata.py"
    shutil.copy(SRC_FILE, tmp)
    out = subprocess.run([sys.executable, PATCH, str(tmp)], capture_output=True, text=True)
    assert out.returncode == 0 and "already patched" in out.stdout
    assert not (tmp_path / "train_lowdata.py.orig").exists()


def _tiny_hmem(n=24, V=40, T=10, C=4):
    from model import TransformerEncoder
    torch.manual_seed(0)
    enc = TransformerEncoder(vocab_size=V, embed_dim=32, num_heads=4, num_layers=1, ffn_dim=64,
                             max_len=T, dropout=0.0, num_classes=C)
    model = TL.HMemClassifier(enc, 4, 32, C).eval()
    g = torch.Generator().manual_seed(1)
    tok = torch.randint(2, V, (n, T), generator=g)
    ds = TensorDataset(tok, torch.zeros(n, T, dtype=torch.bool), torch.arange(n) % C)
    return model, ds


def test_mask_equals_removing_own_slot():
    model, ds = _tiny_hmem()
    TL.refresh_memory(model, ds, "cpu")
    mem = model.hmem
    E, L, I = mem.mem_embeddings.clone(), mem.mem_labels.clone(), mem.mem_indices.clone()
    tok, pad, _ = ds.tensors
    with torch.no_grad():
        z = model.encoder.encode(tok, pad)
        for i in (0, 7, 23):
            masked = mem(z[i:i + 1], query_positions=torch.tensor([i]))
            keep = torch.arange(len(L)) != i
            mem.set_memory(E[keep], L[keep], I[keep])
            removed = mem(z[i:i + 1], query_positions=None)
            mem.set_memory(E, L, I)
            assert torch.allclose(masked, removed, atol=1e-6)
            unmasked = mem(z[i:i + 1], query_positions=None)
            assert not torch.allclose(masked, unmasked, atol=1e-6)


def test_batch_positions_align_with_memory_slots():
    model, ds = _tiny_hmem()
    TL.refresh_memory(model, ds, "cpu")
    loader = DataLoader(TL.IndexedDataset(ds), batch_size=5, shuffle=True,
                        generator=torch.Generator().manual_seed(29))
    with torch.no_grad():
        for tok, pad, lbl, pos in loader:
            assert torch.equal(tok, ds.tensors[0][pos])                  # same examples
            assert torch.equal(lbl, model.hmem.mem_labels[pos])          # same slots
            z = model.get_embeddings(tok, pad)
            assert torch.allclose(z, model.hmem.mem_embeddings[pos], atol=1e-5)
