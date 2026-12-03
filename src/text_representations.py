"""Reusable tokenizers and token statistics for UIT-ViSFD."""

import re

import numpy as np
from nltk.tokenize import wordpunct_tokenize
from tokenizers import Tokenizer, models, pre_tokenizers, trainers


def nltk_words(text: str) -> list[str]:
    """Keep WordPunct tokens that contain at least one Unicode letter or number."""
    return [word for word in wordpunct_tokenize(text) if any(char.isalnum() for char in word)]


def sentences(text):
    return [part.strip() for part in re.split(r'[.!?…]+', text) if part.strip()]


def fit_bpe(texts):
    tokenizer = Tokenizer(models.BPE(unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=8000, special_tokens=['[UNK]']
    ))
    return tokenizer


def token_stats(documents, vocab, unknown=None):
    lengths = [len(doc) for doc in documents]
    total = sum(lengths)
    missing = sum(token == unknown or token not in vocab
                  for doc in documents for token in doc)
    return len(vocab), float(np.mean(lengths)), missing / total if total else np.nan
