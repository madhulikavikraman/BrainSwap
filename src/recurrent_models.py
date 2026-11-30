"""
Spiking network and its non-spiking twin: shared layers, a classifier and a next-word model.

Rebuilt from docs/spiking-work-log.pdf; docs/PROVENANCE.md lists the details the log leaves
open. Both modes have the same parameters and, for a given seed, the same starting weights.
The only difference is what a unit sends:
  spike    1 if drive >= theta, else 0 (surrogate gradient: derivative of the sigmoid below)
  analog   sigmoid(slope * (drive - theta))

Layers run one after another over the whole text. Nothing feeds back from a higher layer, so
this gives the same result as running all layers token by token. stream_step() does the
token-by-token version, carrying the state, for decisions on partial input.
"""
import torch
import torch.nn as nn

DECAY = 0.9
FFN_MULT = 5
THETA = 1.0
SLOPE = 5.0
TRUNCATION = 8      # tokens between gradient cuts
PAD_ID = 0
MODES = ("spike", "analog")


class SpikeFunction(torch.autograd.Function):
    """All-or-nothing output with the sigmoid's derivative as its gradient."""

    @staticmethod
    def forward(ctx, drive, theta, slope):
        ctx.save_for_backward(drive)
        ctx.theta, ctx.slope = theta, slope
        return (drive >= theta).to(drive.dtype)

    @staticmethod
    def backward(ctx, grad):
        drive, = ctx.saved_tensors
        p = torch.sigmoid(ctx.slope * (drive - ctx.theta))
        return grad * ctx.slope * p * (1 - p), None, None


class RecurrentLayer(nn.Module):
    def __init__(self, embed_dim, mode, theta, slope, truncation):
        super().__init__()
        self.mode, self.theta, self.slope, self.truncation = mode, theta, slope, truncation
        self.in_proj = nn.Linear(embed_dim, embed_dim)
        self.rec_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, FFN_MULT * embed_dim),
            nn.GELU(),
            nn.Linear(FFN_MULT * embed_dim, embed_dim),
        )

    def emit(self, drive):
        if self.mode == "spike":
            return SpikeFunction.apply(drive, self.theta, self.slope)
        return torch.sigmoid(self.slope * (drive - self.theta))

    def forward(self, x, valid, state=None):
        """x (B, T, d), valid (B, T) bool -> outputs (B, T, d), (potential, last output)."""
        projected = self.in_proj(x)
        potential, out = state if state is not None else (
            torch.zeros_like(projected[:, 0]), torch.zeros_like(projected[:, 0]))
        outputs = []
        for t in range(x.shape[1]):
            if t > 0 and t % self.truncation == 0:
                potential, out = potential.detach(), out.detach()
            new = DECAY * potential + projected[:, t] + self.rec_proj(out)
            h = self.norm(new)
            emitted = self.emit(h + self.ff(h))
            keep = valid[:, t].unsqueeze(-1)
            potential = torch.where(keep, new - emitted, potential)
            out = torch.where(keep, emitted, out)
            outputs.append(out)
        return torch.stack(outputs, dim=1), (potential, out)


class RecurrentTrunk(nn.Module):
    """Word and position tables, recurrent layers and the final normalisation."""

    def __init__(self, vocab_size, embed_dim, num_layers, max_len, mode,
                 theta, slope, truncation):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if truncation < 1:
            raise ValueError("truncation must be at least 1")
        self.tok_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        self.layers = nn.ModuleList([
            RecurrentLayer(embed_dim, mode, theta, slope, truncation)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.normal_(self.tok_emb.weight, 0.0, 0.02)
        nn.init.normal_(self.pos_emb.weight, 0.0, 0.02)

    def forward(self, tokens, valid, states=None, start=0, meter=None):
        pos = torch.arange(start, start + tokens.shape[1], device=tokens.device).unsqueeze(0)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        new_states = []
        for i, layer in enumerate(self.layers):
            x, state = layer(x, valid, states[i] if states is not None else None)
            new_states.append(state)
            if meter is not None:
                meter.update(f"layer{i + 1}", x, valid)
        return self.norm(x), new_states


class RecurrentClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=256, num_layers=4, max_len=128,
                 mode="spike", theta=THETA, slope=SLOPE, truncation=TRUNCATION):
        super().__init__()
        self.trunk = RecurrentTrunk(vocab_size, embed_dim, num_layers, max_len, mode,
                                    theta, slope, truncation)
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens, pad_mask, meter=None, **_):
        valid = ~pad_mask
        length = max(1, int(valid.sum(1).max()))   # skip columns that are all padding
        tokens, valid = tokens[:, :length], valid[:, :length]
        x, _ = self.trunk(tokens, valid, meter=meter)
        mask = valid.unsqueeze(-1).to(x.dtype)
        return self.head((x * mask).sum(1) / mask.sum(1).clamp(min=1))

    def stream_step(self, token, cache=None):
        """Read one more real token per text, (B,) -> logits and the updated cache."""
        states, total, count = cache if cache is not None else (None, 0.0, 0)
        valid = torch.ones_like(token, dtype=torch.bool).unsqueeze(1)
        x, states = self.trunk(token.unsqueeze(1), valid, states, start=count)
        total, count = total + x[:, 0], count + 1
        return self.head(total / count), (states, total, count)


class RecurrentDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, num_layers=4, max_len=128,
                 mode="spike", theta=THETA, slope=SLOPE, truncation=TRUNCATION):
        super().__init__()
        self.trunk = RecurrentTrunk(vocab_size, embed_dim, num_layers, max_len, mode,
                                    theta, slope, truncation)
        self.lm_head = nn.Linear(embed_dim, vocab_size)
        nn.init.normal_(self.lm_head.weight, 0.0, 0.02)
        nn.init.zeros_(self.lm_head.bias)

    def forward(self, tokens, pad_mask=None, meter=None):
        x, _ = self.trunk(tokens, tokens != PAD_ID, meter=meter)
        return self.lm_head(x)
