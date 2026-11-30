"""Spiking network and its twin: spec details, size, padding, gradient cuts and streaming."""
import pytest
import torch
import torch.nn.functional as F

import registry as R
from recurrent_models import RecurrentLayer, SpikeFunction

TINY = dict(embed_dim=16, num_layers=2, max_len=24)
V, C = 40, 3


def _pair(**arch):
    models = []
    for name in ("spiking", "analog"):
        torch.manual_seed(0)
        models.append(R.build(name, vocab_size=V, num_classes=C, **{**TINY, **arch}))
    return models


def test_parameter_count_matches_the_work_log():
    for name in ("spiking", "analog"):
        assert R.count_params(name, vocab_size=20000, num_classes=4) == 8_309_252


def test_twins_start_from_identical_weights():
    a, b = (m.state_dict() for m in _pair())
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_surrogate_gradient_is_the_sigmoid_derivative():
    drive = torch.tensor([0.2, 1.0, 1.7], requires_grad=True)
    out = SpikeFunction.apply(drive, 1.0, 5.0)
    assert out.tolist() == [0.0, 1.0, 1.0]
    out.sum().backward()
    p = torch.sigmoid(5 * (drive.detach() - 1))
    assert torch.allclose(drive.grad, 5 * p * (1 - p))


@pytest.mark.parametrize("mode", ["spike", "analog"])
def test_layer_follows_the_update_rule(mode):
    torch.manual_seed(1)
    layer = RecurrentLayer(8, mode, 1.0, 5.0, 8)
    x = torch.randn(2, 3, 8)
    outputs, _ = layer(x, torch.ones(2, 3, dtype=torch.bool))
    u = s = torch.zeros(2, 8)
    for t in range(3):
        u = 0.9 * u + layer.in_proj(x[:, t]) + layer.rec_proj(s)
        h = layer.norm(u)
        drive = h + layer.ff(h)
        s = (drive >= 1).float() if mode == "spike" else torch.sigmoid(5 * (drive - 1))
        u = u - s
        assert torch.allclose(outputs[:, t], s, atol=1e-6)
    if mode == "spike":
        assert set(outputs.unique().tolist()) <= {0.0, 1.0}


@pytest.mark.parametrize("name", ["spiking", "analog"])
def test_padding_changes_nothing(name):
    torch.manual_seed(0)
    m = R.build(name, vocab_size=V, num_classes=C, **TINY).eval()
    short = torch.randint(2, V, (1, 5))
    padded = F.pad(short, (0, 7))
    long = torch.randint(2, V, (1, 12))          # keeps the padded columns from being trimmed
    batch = torch.cat([padded, long])
    alone = m(short, short == 0)
    together = m(batch, batch == 0)
    assert torch.allclose(alone[0], together[0], atol=1e-5)
    _, states = m.trunk(padded, padded != 0)
    _, short_states = m.trunk(short, short != 0)
    for (u, s), (u2, s2) in zip(states, short_states):
        assert torch.allclose(u, u2, atol=1e-6) and torch.allclose(s, s2, atol=1e-6)


def test_gradients_stop_at_each_cut_but_state_carries_on():
    torch.manual_seed(0)
    layer = RecurrentLayer(8, "analog", 1.0, 5.0, 4)
    x = torch.randn(1, 8, 8, requires_grad=True)
    valid = torch.ones(1, 8, dtype=torch.bool)
    out, _ = layer(x, valid)
    out[:, 7].sum().backward()
    assert x.grad[:, :4].abs().sum() == 0 and x.grad[:, 4:].abs().sum() > 0
    uncut = RecurrentLayer(8, "analog", 1.0, 5.0, 100)
    uncut.load_state_dict(layer.state_dict())
    assert torch.allclose(out, uncut(x, valid)[0])


@pytest.mark.parametrize("name", ["spiking", "analog"])
def test_streaming_matches_reading_the_whole_text(name):
    torch.manual_seed(0)
    m = R.build(name, vocab_size=V, num_classes=C, **TINY).eval()
    tokens = torch.randint(2, V, (3, 10))
    cache = None
    with torch.no_grad():
        for t in range(10):
            logits, cache = m.stream_step(tokens[:, t], cache)
            whole = m(tokens[:, :t + 1], tokens[:, :t + 1] == 0)
            assert torch.allclose(logits, whole, atol=1e-5)


@pytest.mark.parametrize("name", ["spiking", "analog"])
def test_decoder_cannot_see_the_future(name):
    torch.manual_seed(0)
    m = R.build(name, vocab_size=V, **TINY).eval()
    a = torch.randint(2, V, (2, 10))
    b = a.clone()
    b[:, 6:] = torch.randint(2, V, (2, 4))
    assert torch.allclose(m(a)[:, :6], m(b)[:, :6])


@pytest.mark.parametrize("name", ["spiking", "analog"])
def test_every_parameter_gets_a_gradient(name):
    torch.manual_seed(0)
    m = R.build(name, vocab_size=V, num_classes=C, **TINY)
    tokens = torch.randint(2, V, (8, 12))
    F.cross_entropy(m(tokens, tokens == 0), torch.arange(8) % C).backward()
    for key, p in m.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, key
