"""
ESTIMATED inference energy from operation counts and dataset-wide firing rates.

These are estimates, not measurements: no hardware energy is measured anywhere in this
project. Every table that uses them must say "estimated energy".

Method (as in Lv et al. 2023 and SpikeBERT): count operations per example and price them at
45 nm, 32-bit float costs from Horowitz (2014), "Computing's energy problem", ISSCC:
    MAC (multiply + add)  4.6 pJ    for any weight multiply whose input is a real number
    AC  (add only)        0.9 pJ    for a weight "multiply" whose input is a 0/1 spike, which
                                    only happens when the spike is 1, i.e. rate x fan-out
A spiking layer's cost is (spike-driven ops x firing rate x AC) + (real-input ops x MAC).
Element-wise ops, normalisation, softmax and memory traffic are not counted (stated in
every table footnote); this favours neither model family much but it is an approximation.

    meter = FiringRateMeter()
    meter.update("layer1", spikes, valid)        # spikes (B,T,D) in {0,1}, valid (B,T) bool
    rates = meter.rates()                        # dataset-wide, padding excluded
    ops = recurrent_layer_ops(d=256, ffn_mult=5, layers=4, spiking=True)
    est = estimate_energy(ops, rates, steps=mean_valid_tokens)
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn

E_MAC_PJ = 4.6
E_AC_PJ = 0.9
SOURCE = "Horowitz (2014), ISSCC; 45 nm, 32-bit float: MAC 4.6 pJ, AC 0.9 pJ"
LABEL = "estimated energy (operation counts x 45 nm costs; not measured)"


class FiringRateMeter:
    """Accumulates spikes over a whole dataset; padding positions are excluded."""

    def __init__(self):
        self.spikes: Dict[str, float] = {}
        self.slots: Dict[str, float] = {}

    @torch.no_grad()
    def update(self, name: str, spikes: torch.Tensor, valid: Optional[torch.Tensor] = None):
        s = spikes.detach().float()
        if valid is None:
            n_spk, n_slot = s.sum().item(), float(s.numel())
        else:
            v = valid.to(s.device).float()
            while v.dim() < s.dim():
                v = v.unsqueeze(-1)
            n_spk = (s * v).sum().item()
            n_slot = (v.expand_as(s)).sum().item()
        self.spikes[name] = self.spikes.get(name, 0.0) + n_spk
        self.slots[name] = self.slots.get(name, 0.0) + n_slot

    def rates(self) -> Dict[str, float]:
        return {k: (self.spikes[k] / self.slots[k] if self.slots[k] else float("nan"))
                for k in self.spikes}


@dataclass(frozen=True)
class LayerOps:
    name: str
    ops_per_step: int            # weight multiplies per token step if every input were non-zero
    input_kind: str              # "spike" -> priced as rate x AC; "real" -> MAC
    rate_key: Optional[str] = None   # which firing rate drives it (for "spike" inputs)


def recurrent_layer_ops(d: int = 256, ffn_mult: int = 5, layers: int = 4,
                        spiking: bool = True) -> List[LayerOps]:
    """Ops per token step for the Stage 4 recurrent model (Roshan's spec).

    Per layer: input projection (d x d), recurrent projection (d x d), FFN (d -> ffn_mult*d -> d).
    In spike mode, layer l's input projection reads layer l-1's spikes (layer 1 reads the real-
    valued word embedding) and its recurrent projection reads its own spikes from t-1. The FFN
    reads the normalised membrane potential, which is real-valued, so it is MAC in both modes.
    """
    out = []
    for l in range(1, layers + 1):
        in_kind = "spike" if (spiking and l > 1) else "real"
        out.append(LayerOps(f"layer{l}.in_proj", d * d, in_kind, f"layer{l - 1}" if in_kind == "spike" else None))
        rec_kind = "spike" if spiking else "real"
        out.append(LayerOps(f"layer{l}.rec_proj", d * d, rec_kind, f"layer{l}" if spiking else None))
        out.append(LayerOps(f"layer{l}.ffn", 2 * d * ffn_mult * d, "real"))
    return out


def transformer_encoder_ops(T: int, d: int = 256, ffn: int = 1024, layers: int = 4) -> int:
    """Weight + attention multiplies per example (all real-valued -> MAC).

    Per layer: q/k/v/out projections 4*T*d^2, scores T^2*d, weighted sum T^2*d, FFN 2*T*d*ffn.
    The classification head (d x classes, once per example) is negligible and left out for
    both families.
    """
    per_layer = 4 * T * d * d + 2 * T * T * d + 2 * T * d * ffn
    return layers * per_layer


def kwta_encoder_ops(T: int, d: int = 256, ffn: int = 1024, layers: int = 4,
                     kwta_frac: Optional[float] = None) -> dict:
    """Weight + attention multiplies per example for a transformer encoder whose feed-forward
    hidden layer keeps only the top k = ceil(kwta_frac * ffn) units per token (exploratory).

    The first feed-forward linear stays dense: every hidden value must be computed to find the
    top k. The second linear only needs to read the k kept units, so it costs T*k*d instead of
    T*ffn*d. All inputs are real-valued, so everything is priced as MAC. kwta_frac=None gives
    the dense count, equal to transformer_encoder_ops.
    """
    from model import kwta_k
    k = ffn if kwta_frac is None else kwta_k(ffn, kwta_frac)
    parts = {"attention_projections": 4 * T * d * d, "attention_scores": 2 * T * T * d,
             "ffn_in": T * d * ffn, "ffn_out": T * k * d}
    per_layer = sum(parts.values())
    return {"total": layers * per_layer, "per_layer": parts, "k": k, "T": T,
            "label": LABEL, "source": SOURCE}


def estimate_energy(layer_ops: List[LayerOps], rates: Optional[Dict[str, float]] = None,
                    steps: float = 1.0) -> dict:
    """Energy per example (pJ) for `steps` token steps of `layer_ops`."""
    rates = rates or {}
    n_mac = n_ac = 0.0
    breakdown = {}
    for op in layer_ops:
        if op.input_kind == "spike":
            if op.rate_key not in rates:
                raise KeyError(f"no firing rate for {op.rate_key!r} (needed by {op.name})")
            ac = op.ops_per_step * rates[op.rate_key] * steps
            n_ac += ac
            breakdown[op.name] = {"ac": ac, "pj": ac * E_AC_PJ}
        elif op.input_kind == "real":
            mac = op.ops_per_step * steps
            n_mac += mac
            breakdown[op.name] = {"mac": mac, "pj": mac * E_MAC_PJ}
        else:
            raise ValueError(op.input_kind)
    return {"pj": n_mac * E_MAC_PJ + n_ac * E_AC_PJ, "n_mac": n_mac, "n_ac": n_ac,
            "steps": steps, "breakdown": breakdown, "label": LABEL, "source": SOURCE}


def dense_energy(n_mac: float) -> dict:
    return {"pj": n_mac * E_MAC_PJ, "n_mac": n_mac, "n_ac": 0.0, "label": LABEL, "source": SOURCE}


def max_saving_fraction(layer_ops: List[LayerOps]) -> float:
    """Upper bound on the saving vs an all-MAC twin, reached at firing rate 0.

    = (spike-driven ops / all ops) x (1 - 0 * AC/MAC). Useful to state BEFORE results how much
    spiking could save at most under a given architecture.
    """
    total = sum(o.ops_per_step for o in layer_ops)
    spk = sum(o.ops_per_step for o in layer_ops if o.input_kind == "spike")
    return spk / total if total else 0.0


def count_linear_macs(model: nn.Module, *inputs) -> int:
    """MACs in nn.Linear modules that are CALLED during one forward pass.

    Not counted: attention score/weighted-sum matmuls, and all of nn.MultiheadAttention's
    projections (it uses its weights functionally, so no hook fires). For transformers use
    transformer_encoder_ops(); this helper is for the recurrent models, whose projections
    are plain nn.Linear calls.
    """
    total = [0]

    def hook(mod, inp, out):
        x = inp[0]
        total[0] += (x.numel() // mod.in_features) * mod.in_features * mod.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Linear)]
    try:
        with torch.no_grad():
            model(*inputs)
    finally:
        for h in hs:
            h.remove()
    return total[0]
