"""Task logic: controls, open intents, damaged text, recall, streaming, diagnostics, datasets."""
import numpy as np
import pytest
import torch

import corruption_test
import cost_tests
import data_pipeline
import lowdata_controls
import memory_diagnostics
import open_intents
import open_intents_test
import registry as R
import text_data
import train_lowdata
import train_recall
from prepare_data import agnews_vocab, split_train

TINY = dict(embed_dim=16, num_heads=2, num_layers=1, ffn_dim=32, max_len=12, dropout=0.0)


# ── datasets ─────────────────────────────────────────────────────────────────

def test_agnews_vocabulary_breaks_ties_alphabetically_and_keeps_digits():
    assert list(agnews_vocab(["b a 9 b", "a 9 c"])) == ["<pad>", "<unk>", "9", "a", "b", "c"]


def test_byte_dataset_truncates_pads_and_handles_empty_text():
    ds = text_data.make_dataset(["abc", "é" * 5, ""], [0, 1, 0], {}, {"tokenizer": "bytes"}, 4)
    tokens, pad, _ = ds[0]
    assert tokens.tolist() == [ord(c) + 2 for c in "abc"] + [0] and pad.tolist() == [False] * 3 + [True]
    assert ds[1][0].tolist() == [0xC3 + 2, 0xA9 + 2] * 2
    assert ds[2][0].tolist() == [data_pipeline.UNK_ID, 0, 0, 0]


def test_default_dataset_is_the_phase1_one():
    ds = text_data.make_dataset(["hi there"], [0], {"hi": 2}, {})
    assert isinstance(ds, data_pipeline.NewsgroupDataset)


def test_split_is_stratified_disjoint_and_repeatable():
    labels = [0] * 50 + [1] * 30
    a = split_train([str(i) for i in range(80)], labels)
    assert a == split_train([str(i) for i in range(80)], labels)
    assert sorted(a["train"][2] + a["val"][2]) == list(range(80))
    assert (a["val"][1].count(0), a["val"][1].count(1)) == (5, 3)


# ── controls ─────────────────────────────────────────────────────────────────

def test_knn_vote_matches_a_direct_loop():
    g = torch.Generator().manual_seed(0)
    memory, queries = torch.randn(12, 5, generator=g), torch.randn(7, 5, generator=g)
    labels = torch.arange(12) % 3
    similarity = lowdata_controls.cosine_similarity(queries, memory)
    expected = []
    for row in similarity:
        votes = [0.0] * 3
        for i in row.topk(4).indices.tolist():
            votes[labels[i]] += row[i].item()
        expected.append(int(np.argmax(votes)))
    assert lowdata_controls.knn_predict(memory, labels, queries, 3, 4).tolist() == expected


def test_pick_keeps_the_first_of_tied_options():
    assert lowdata_controls.pick((1, 3, 5), {1: 0.2, 3: 0.7, 5: 0.7}.get) == (3, 0.7)


# ── H2 ───────────────────────────────────────────────────────────────────────

def test_class_split_is_the_registered_one():
    import random
    seen, unseen = open_intents.split_classes()
    assert set(unseen) == set(random.Random(544).sample(range(77), 27))
    assert len(seen) == 50 and not set(seen) & set(unseen)


def test_new_examples_are_nested():
    labels = [c for c in (3, 5, 8) for _ in range(12)]
    draws = open_intents_test.draw_new_examples([f"t{i}" for i in range(36)], labels, [3, 8], seed=27)
    one, five, ten = (set(draws[k][0]) for k in (1, 5, 10))
    assert one < five < ten and (len(one), len(five), len(ten)) == (2, 10, 20)
    assert set(draws[5][1]) == {3, 8}


def test_open_memory_can_answer_with_labels_added_later():
    torch.manual_seed(0)
    model = R.build("hmem_open", vocab_size=30, num_classes=2, **TINY).eval()
    stored = torch.randn(3, 16)
    model.hmem.num_labels = 4
    model.hmem.set_memory(stored, torch.tensor([0, 1, 3]), torch.arange(3))
    log_votes = model.from_embeddings(torch.randn(5, 16))
    assert log_votes.shape == (5, 4)
    assert torch.allclose(log_votes.exp().sum(1), torch.ones(5), atol=1e-4)
    assert (log_votes[:, 2] < log_votes[:, 3]).all()


def test_open_memory_does_not_favour_labels_with_more_examples():
    torch.manual_seed(0)
    model = R.build("hmem_open", vocab_size=30, num_classes=2, **TINY).eval()
    labels = torch.tensor([0] * 25 + [1])
    model.hmem.set_memory(torch.ones(26, 16), labels, torch.arange(26))   # equal similarity
    assert torch.allclose(model.from_embeddings(torch.randn(3, 16)).exp(), torch.full((3, 2), 0.5))


def test_open_memory_training_vote_ignores_the_hidden_example():
    torch.manual_seed(0)
    model = R.build("hmem_open", vocab_size=30, num_classes=2, **TINY).eval()
    model.hmem.set_memory(torch.ones(6, 16), torch.tensor([0, 0, 0, 1, 1, 1]), torch.arange(6))
    log_votes = model.from_embeddings(torch.randn(2, 16), torch.tensor([0, 4]))
    assert torch.allclose(log_votes.exp(), torch.full((2, 2), 0.5))


def test_harmonic_mean_prototypes_and_ranks():
    assert open_intents.harmonic_mean(0.0, 0.0) == 0.0
    assert open_intents.harmonic_mean(1.0, 0.5) == pytest.approx(2 / 3)
    memory = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    predicted = open_intents.prototype_predict(memory, torch.tensor([4, 4, 9]),
                                               torch.tensor([[1.0, 0.1], [0.1, 1.0]]))
    assert predicted.tolist() == [4, 9]
    ranks = open_intents.first_unseen_rank(torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]]),
                                           torch.tensor([False, False, True]))
    assert ranks.tolist() == [3, 1]


def test_finetuning_keeps_the_original_model_and_seen_outputs():
    torch.manual_seed(0)
    model = R.build("baseline", vocab_size=30, num_classes=2, **TINY).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    tokens = torch.randint(2, 30, (6, 12))
    ds = torch.utils.data.TensorDataset(tokens, tokens == 0, torch.tensor([0, 2, 0, 2, 0, 2]))
    tuned = open_intents_test.finetune(model, [0, 2], 3, ds, ds, "cpu", seed=27, steps=0)
    assert torch.equal(tuned.encoder.head.weight[[0, 2]], before["encoder.head.weight"])
    open_intents_test.finetune(model, [0, 2], 3, ds, ds, "cpu", seed=27, steps=2)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


# ── H3 ───────────────────────────────────────────────────────────────────────

WORDS = "my card was not working at the shop today again".split()


@pytest.mark.parametrize("kind", corruption_test.KINDS)
def test_damage_is_repeatable_and_grows_with_level(kind):
    assert corruption_test.damage(WORDS, kind, 0.0, 3) == WORDS
    damaged = {p: corruption_test.damage(WORDS, kind, p, 3) for p in corruption_test.LEVELS}
    assert damaged[0.3] == corruption_test.damage(WORDS, kind, 0.3, 3)
    if kind == "typos":
        changed = {p: {i for i, w in enumerate(words) if w != WORDS[i]} for p, words in damaged.items()}
        assert changed[0.1] <= changed[0.3] <= changed[0.6]
    else:
        assert len(damaged[0.0]) >= len(damaged[0.1]) >= len(damaged[0.3]) >= len(damaged[0.6]) >= 1


def test_truncation_lengths_and_minimum_text():
    assert [len(corruption_test.damage(WORDS, "truncate", p, 0)) for p in (0.1, 0.3, 0.6)] == [9, 7, 4]
    for kind in corruption_test.KINDS:
        assert all(len(corruption_test.damage(["a"], kind, 0.6, i)) == 1 for i in range(20))
    assert all(w for i in range(50) for w in corruption_test.damage(["a", "bb"], "typos", 0.6, i))


# ── H4 ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("pairs", train_recall.PAIR_COUNTS)
def test_every_answer_is_the_value_paired_with_its_question(pairs):
    tokens, is_answer = train_recall.make_batch(3, pairs, torch.Generator().manual_seed(1))
    assert tokens.shape[1] <= train_recall.MAX_LEN
    assert is_answer.sum(1).tolist() == [min(pairs, train_recall.MAX_QUESTIONS)] * 3
    for row, mask in zip(tokens.tolist(), is_answer.tolist()):
        lookup = dict(zip(row[:2 * pairs:2], row[1:2 * pairs:2]))
        assert len(lookup) == pairs
        for i in range(2 * pairs, len(row), 2):
            assert mask[i + 1] and not mask[i] and row[i + 1] == lookup[row[i]]


def test_recall_models_are_the_same_size():
    from model import count_params
    with torch.device("meta"):
        sizes = [count_params(train_recall.build_model(v, max_len=train_recall.MAX_LEN)[0])
                 for v in train_recall.VARIANTS]
    assert max(sizes) / min(sizes) - 1 < R.PARAM_MATCH_TOL


# ── S3, S4 and training options ──────────────────────────────────────────────

def test_prefix_keeps_the_first_part_of_the_real_tokens():
    tokens = torch.tensor([5, 6, 7, 8, 9, 0, 0])
    ds = cost_tests.PrefixDataset([(tokens, tokens == 0, 1)], 0.5)
    assert ds[0][0].tolist() == [5, 6, 7, 0, 0, 0, 0] and tokens.tolist()[4] == 9
    assert [cost_tests.prefix_length(128, f) for f in (0.1, 1.0)] == [13, 128]


@pytest.mark.parametrize("name", ["baseline", "spiking"])
def test_micro_batches_give_the_full_batch_gradient(name):
    torch.manual_seed(0)
    model = R.build(name, vocab_size=30, num_classes=3, **TINY)
    tokens, labels = torch.randint(2, 30, (10, 12)), torch.arange(10) % 3
    criterion = torch.nn.CrossEntropyLoss()
    criterion(model(tokens, tokens == 0), labels).backward()
    full = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    train_lowdata._accumulate(model, criterion, tokens, tokens == 0, labels, 4)
    for p, expected in zip(model.parameters(), full):
        assert torch.allclose(p.grad, expected, atol=1e-5)


# ── memory diagnostics ───────────────────────────────────────────────────────

@pytest.mark.parametrize("name", [n for n in R.names("cls", exploratory=True) if R.get(n).needs_memory])
def test_classifying_saved_embeddings_matches_forward(name):
    torch.manual_seed(0)
    model = R.build(name, vocab_size=30, num_classes=3, **TINY).eval()
    R.fill_random_memory(model, name, 9, 3, embed_dim=TINY["embed_dim"])
    tokens = torch.randint(2, 30, (4, 12))
    z = model.get_embeddings(tokens, tokens == 0)
    assert torch.equal(model.from_embeddings(z), model(tokens, tokens == 0))


def test_memory_changes_restore_the_original_memory():
    torch.manual_seed(0)
    model = R.build("hmem_open", vocab_size=30, num_classes=3, **TINY).eval()
    stored, labels = torch.randn(9, 16), torch.arange(9) % 3
    model.hmem.set_memory(stored, labels, torch.arange(9))
    changes = memory_diagnostics.memory_changes(model, torch.randn(12, 16), torch.arange(12) % 3, "cpu")
    assert model.hmem.mem_embeddings is not None and torch.equal(model.hmem.mem_labels, labels)
    assert torch.equal(model.hmem.mem_embeddings, stored)
    assert set(changes) == {"unchanged", "zeroed", "shuffled", "swapped"}


def test_slot_usage_ignores_padding_and_adds_up():
    torch.manual_seed(0)
    model = R.build("bank16", vocab_size=30, **TINY).eval()
    tokens = torch.randint(2, 30, (2, 10))
    tokens[1, 6:] = 0
    expected = model(tokens)
    with memory_diagnostics.SlotUsage(model) as usage:
        usage.read(tokens)
    layer = usage.summary()[0]
    assert usage.queries == 16 and 0 < layer["attention_on_slots"] < 1
    assert len(layer["share_per_slot"]) == 16 and sum(layer["share_per_slot"]) == pytest.approx(1)
    assert torch.equal(model(tokens), expected)   # the hooks are gone
