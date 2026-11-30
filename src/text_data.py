"""
Text-to-token datasets, chosen by the "tokenizer" entry in a dataset's config.json.

  words         shared tokenizer (data_pipeline.py); the default when the entry is missing
  words_digits  AG News tokenizer from the work log: keeps digits
  bytes         one token per UTF-8 byte (id = byte + 2), used for long inputs
"""
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_pipeline  # noqa: E402

BYTE_OFFSET = 2
BYTE_VOCAB_SIZE = 256 + BYTE_OFFSET
_WORDS_DIGITS_RE = re.compile(r"\w+|[^\w\s]")


def tokenize_with_digits(text):
    return _WORDS_DIGITS_RE.findall(text.lower())


class EncodedTextDataset(torch.utils.data.Dataset):
    """Encodes each text when it is read; items are (tokens, pad_mask, label)."""

    def __init__(self, texts, labels, encode, max_len):
        self.texts, self.labels, self.encode, self.max_len = texts, labels, encode, max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        ids = self.encode(self.texts[i], self.max_len)
        tokens = torch.full((self.max_len,), data_pipeline.PAD_ID, dtype=torch.long)
        tokens[:len(ids)] = torch.as_tensor(ids)
        return (tokens, tokens == data_pipeline.PAD_ID,
                torch.tensor(self.labels[i], dtype=torch.long))


def _encode_bytes(text, max_len):
    raw = np.frombuffer(text.encode("utf-8")[:max_len], dtype=np.uint8)
    return raw.astype(np.int64) + BYTE_OFFSET if len(raw) else [data_pipeline.UNK_ID]


def make_dataset(texts, labels, vocab, config, max_len=data_pipeline.MAX_LEN):
    tokenizer = config.get("tokenizer", "words")
    if tokenizer == "bytes":
        return EncodedTextDataset(texts, labels, _encode_bytes, max_len)
    if tokenizer == "words" and max_len >= data_pipeline.MAX_LEN:
        return data_pipeline.NewsgroupDataset(texts, labels, vocab)
    split = {"words": data_pipeline.tokenize, "words_digits": tokenize_with_digits}[tokenizer]

    def encode(text, length):
        ids = [vocab.get(w, data_pipeline.UNK_ID) for w in split(text)[:length]]
        return ids or [data_pipeline.UNK_ID]

    return EncodedTextDataset(texts, labels, encode, max_len)
