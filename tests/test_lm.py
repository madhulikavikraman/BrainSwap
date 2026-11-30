"""Backbone contracts on the pinned tokenizer: single-token candidates and clean boundaries."""

import pytest

import constants
import evaluate

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tokenizer():
    try:
        name, revision = constants.MODELS[constants.DEFAULT_MODEL]
        return transformers.AutoTokenizer.from_pretrained(name, revision=revision)
    except OSError:
        pytest.skip("pinned tokenizer is not cached")


def test_candidates_are_single_tokens_at_every_question_boundary(tokenizer, dev_manifest):
    for relation, values in constants.CANDIDATES.items():
        ids = [tokenizer(" " + v).input_ids for v in values]
        assert all(len(i) == 1 for i in ids)
        for prompt_format in constants.PROMPT_FORMATS:
            for template in (constants.CANONICAL_QUESTION[relation], dev_manifest["paraphrase_question"][relation]):
                prompt = evaluate.render_prompt(["Kalo lives in Paris."], template.format(s="Kalomi"), prompt_format)
                base = tokenizer(prompt).input_ids
                for value, value_ids in zip(values, ids):
                    assert tokenizer(prompt + " " + value).input_ids == base + value_ids
