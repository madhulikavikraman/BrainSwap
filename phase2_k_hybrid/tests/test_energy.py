"""energy.py: hand-computed estimates, padding-excluded firing rates, op counting."""
import pytest
import torch

import energy as En
import registry as R


def test_constants_are_horowitz_45nm():
    assert En.E_MAC_PJ == 4.6 and En.E_AC_PJ == 0.9
    assert "estimate" in En.LABEL and "not measured" in En.LABEL


def test_firing_rate_excludes_padding():
    m = En.FiringRateMeter()
    spikes = torch.zeros(2, 4, 3)
    spikes[0, :2] = 1.0                 # 6 spikes on valid steps
    spikes[1, 3] = 1.0                  # 3 spikes on a padded step: must not count
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    m.update("layer1", spikes, valid)
    assert m.rates()["layer1"] == pytest.approx(6 / 18)
    m.update("layer1", torch.ones(1, 2, 3), torch.ones(1, 2, dtype=torch.bool))   # accumulates
    assert m.rates()["layer1"] == pytest.approx(12 / 24)


def test_estimate_by_hand():
    ops = [En.LayerOps("a", 100, "real"), En.LayerOps("b", 200, "spike", "a")]
    e = En.estimate_energy(ops, {"a": 0.25}, steps=10)
    assert e["n_mac"] == 1000 and e["n_ac"] == pytest.approx(500)
    assert e["pj"] == pytest.approx(1000 * 4.6 + 500 * 0.9)
    with pytest.raises(KeyError):
        En.estimate_energy(ops, {}, steps=1)


def test_recurrent_spec_bounds_the_possible_saving():
    """Under Roshan's spec only the projections read spikes; the 5x FFN reads real values.
    So the estimated saving can be at most ~14.6%, whatever the firing rate. Stated in
    PREDICTIONS.md (S2) before any result."""
    spk = En.recurrent_layer_ops(256, 5, 4, spiking=True)
    ana = En.recurrent_layer_ops(256, 5, 4, spiking=False)
    assert sum(o.ops_per_step for o in spk) == sum(o.ops_per_step for o in ana) == 4 * 786_432
    assert En.max_saving_fraction(spk) == pytest.approx(458_752 / 3_145_728)   # 0.1458
    assert En.max_saving_fraction(ana) == 0.0
    rates = {f"layer{l}": 0.0 for l in range(1, 5)}
    e0 = En.estimate_energy(spk, rates, steps=1)["pj"]
    e_ana = En.estimate_energy(ana, {}, steps=1)["pj"]
    assert 1 - e0 / e_ana == pytest.approx(0.1458, abs=1e-4)


def test_transformer_ops_match_linear_hooks_plus_attention():
    T, d, ffn = 16, 32, 64
    torch.manual_seed(0)
    m = R.build("baseline", vocab_size=50, num_classes=5, embed_dim=d, num_heads=4, num_layers=2,
                ffn_dim=ffn, max_len=T, dropout=0.0).eval()
    tok = torch.randint(2, 50, (1, T)); pad = torch.zeros(1, T, dtype=torch.bool)
    # nn.MultiheadAttention uses its projection weights functionally, so hooks only see the
    # FFN layers and the head: the reason transformer_encoder_ops() exists
    hooked = En.count_linear_macs(m, tok, pad)
    assert hooked == 2 * (2 * T * d * ffn) + d * 5
    assert En.transformer_encoder_ops(T, d, ffn, 2) == 2 * (4 * T * d * d + 2 * T * T * d + 2 * T * d * ffn)
