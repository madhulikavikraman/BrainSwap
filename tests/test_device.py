"""Device auto-detection, and MPS-vs-CPU loss parity on a tiny batch for every family."""
import pytest
import torch
import torch.nn.functional as F

import registry as R
from device import get_device, mps_available, sync

TINY = dict(embed_dim=32, num_heads=4, num_layers=2, ffn_dim=64, max_len=16, dropout=0.0)
V, C = 50, 5


def test_auto_order_and_explicit_choices():
    d = get_device("auto")
    if torch.cuda.is_available():
        assert d.type == "cuda"
    elif mps_available():
        assert d.type == "mps"
    else:
        assert d.type == "cpu"
    assert get_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        get_device("tpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            get_device("cuda")


def _loss(name, device):
    torch.manual_seed(0)
    m = R.build(name, vocab_size=V, num_classes=C, **TINY).to(device).train()
    R.fill_random_memory(m, name, 2 * C, C, embed_dim=TINY["embed_dim"])
    g = torch.Generator().manual_seed(1)
    tok = torch.randint(2, V, (6, TINY["max_len"]), generator=g)
    if R.get(name).family != "gen":
        pad = torch.zeros_like(tok, dtype=torch.bool); pad[0, -5:] = True; tok[pad] = 0
        y = torch.arange(6) % C
        loss = F.cross_entropy(m(tok.to(device), pad.to(device)), y.to(device))
    else:
        logits = m(tok[:, :-1].to(device))
        loss = F.cross_entropy(logits.reshape(-1, V), tok[:, 1:].reshape(-1).to(device))
    loss.backward()
    gnorm = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in m.parameters() if p.grad is not None))
    sync(device)
    return loss.item(), gnorm.item()


@pytest.mark.skipif(not mps_available(), reason="no MPS on this machine")
@pytest.mark.parametrize("name", R.names("cls", exploratory=True) + R.names("gen") + R.names("rnn"))
def test_mps_matches_cpu(name):
    l_cpu, g_cpu = _loss(name, "cpu")
    l_mps, g_mps = _loss(name, "mps")
    assert l_mps == pytest.approx(l_cpu, rel=1e-4, abs=1e-5)
    assert g_mps == pytest.approx(g_cpu, rel=1e-3)
