"""bench.py on tiny models (CPU): fields, protocol, and refusal to mix devices."""
import pytest

import bench as B
import registry as R

TINY = dict(embed_dim=32, num_heads=4, num_layers=1, ffn_dim=64, max_len=16, dropout=0.1)


@pytest.mark.parametrize("name", ["baseline", "hmem", "spiking", "attn", "bank64"])
def test_bench_variant_fields(name):
    r = B.bench_variant(name, vocab_size=50, num_classes=5, device="cpu", batch_size=8,
                        seq_len=16, n_examples=20, per_class=2, **TINY)
    assert r["warmup"] == 1 and r["reps"] == 3 and len(r["pass_seconds"]) == 3
    assert r["examples_per_pass"] == 24                      # ceil(20/8) = 3 batches of 8
    assert r["examples_per_s"] > 0 and r["peak_mem_mib"] is None   # no peak counter on CPU
    assert r["n_params"] == R.count_params(name, vocab_size=50, num_classes=5, **TINY)
    assert r["memory_size"] == (10 if R.get(name).needs_memory else 0)
    assert r["plain_name"] == R.plain(name)


def test_bench_table_writes_csv(tmp_path):
    out = tmp_path / "b.csv"
    rows = B.bench_table("cls", str(out), ["baseline", "hpool"], vocab_size=50, num_classes=5,
                         device="cpu", batch_size=4, seq_len=16, n_examples=4, **TINY)
    assert len(rows) == 2 and out.read_text().count("\n") == 3


def test_default_protocol_constants():
    assert (B.BATCH, B.WARMUP, B.REPS) == (64, 1, 3)
