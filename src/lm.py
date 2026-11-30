"""Frozen backbone: pinned model loading, candidate scoring, token caps and pooled keys."""

import torch
import transformers

import constants


class Backbone:
    """Frozen causal LM that ranks single-token candidate continuations."""

    def __init__(self, model: str = constants.DEFAULT_MODEL, device: str = "cpu"):
        name, revision = constants.MODELS[model]
        self.name = name
        self.revision = revision
        self.device = device
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            name, revision=revision).float().to(device).eval()
        self.context_limit = self.model.config.max_position_embeddings
        self.candidate_ids = {r: self._single_token_ids(vs) for r, vs in constants.CANDIDATES.items()}
        self.forward_passes = 0
        self.prompt_tokens = 0

    def _single_token_ids(self, values: tuple[str, ...]) -> list[int]:
        # shortcut: single-token candidates only; extend scoring for multi-token values.
        ids = [self.tokenizer(" " + v).input_ids for v in values]
        if any(len(i) != 1 for i in ids):
            raise ValueError(f"candidates are not single tokens: {values}")
        return [i[0] for i in ids]

    def check_boundary(self, prompt: str, relation: str) -> None:
        """Fail if appending ' value' to `prompt` does not tokenize as prompt ids + value id."""
        base = self.tokenizer(prompt).input_ids
        for value, value_id in zip(constants.CANDIDATES[relation], self.candidate_ids[relation]):
            if self.tokenizer(prompt + " " + value).input_ids != base + [value_id]:
                raise ValueError(f"candidate {value!r} merges with prompt {prompt[-40:]!r}")

    def token_len(self, text: str) -> int:
        return len(self.tokenizer(text).input_ids)

    def cap_tokens(self, text: str, limit: int) -> str:
        ids = self.tokenizer(text).input_ids
        return text if len(ids) <= limit else self.tokenizer.decode(ids[:limit])

    @torch.no_grad()
    def score(self, prompt: str, relation: str) -> list[float]:
        """Candidate log probabilities for the next token after `prompt`."""
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        if ids.shape[1] > self.context_limit:
            raise ValueError("prompt exceeds the model context")
        self.forward_passes += 1
        self.prompt_tokens += ids.shape[1]
        log_probs = self.model(ids).logits[0, -1].float().log_softmax(-1)
        return log_probs[self.candidate_ids[relation]].tolist()

    @torch.no_grad()
    def pooled(self, text: str) -> torch.Tensor:
        """Mean final hidden state, used only as a retrieval-diagnostic key."""
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        self.forward_passes += 1
        hidden = self.model(ids, output_hidden_states=True).hidden_states[-1][0]
        return torch.nn.functional.normalize(hidden.mean(0).float(), dim=0).cpu()
