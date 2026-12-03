"""NumPy skip-gram with negative sampling and mean document pooling."""

from collections import Counter
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _positive_batches(documents, document_order, window, batch_size):
    """Yield ordered center/context IDs while keeping filtered tokens as gaps."""
    pairs = []
    for document_index in document_order:
        document = documents[document_index]
        for position, center in enumerate(document):
            if center == -1:
                continue
            start = max(0, position - window)
            stop = min(len(document), position + window + 1)
            for adjacent in range(start, stop):
                context = document[adjacent]
                if adjacent != position and context != -1:
                    pairs.append((center, context))
                    if len(pairs) == batch_size:
                        yield np.asarray(pairs, dtype=np.intp).T
                        pairs = []
    if pairs:
        yield np.asarray(pairs, dtype=np.intp).T


def _sgns_step(embeddings, context_embeddings, centers, targets, learning_rate):
    """Update both tables using the mean batch gradient and return total loss."""
    center_vectors = embeddings[centers]
    target_vectors = context_embeddings[targets]
    scores = np.einsum('bd,bkd->bk', center_vectors, target_vectors)
    # The positive target is in column zero. Its loss is softplus(-score).
    scores[:, 0] *= -1
    losses = np.logaddexp(0.0, scores)
    derivatives = np.exp(-np.logaddexp(0.0, -scores))
    derivatives[:, 0] *= -1
    step = -learning_rate / len(centers)

    center_updates = step * np.einsum('bk,bkd->bd', derivatives, target_vectors)
    target_updates = step * derivatives[:, :, None] * center_vectors[:, None, :]
    # Advanced indexing with += drops contributions for repeated indices.
    np.add.at(embeddings, centers, center_updates)
    np.add.at(context_embeddings, targets, target_updates)
    return float(losses.sum(dtype=np.float64))


class MeanWord2Vec(TransformerMixin, BaseEstimator):
    """Learn input embeddings from text and average known token occurrences.

    The tokenizer maps a document to an iterable of tokens. Negative contexts
    are independent draws with replacement from the retained unigram counts
    raised to the power of 0.75. A draw can repeat any context ID, including the
    observed context. ``loss_history_`` contains the mean loss per positive
    pair, including its negative terms, from each epoch.
    """

    def __init__(
        self,
        tokenizer,
        *,
        vector_size=64,
        window=2,
        min_count=2,
        epochs=5,
        negative_samples=5,
        batch_size=512,
        seed=42,
        learning_rate=1.0,
    ):
        self.tokenizer = tokenizer
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.negative_samples = negative_samples
        self.batch_size = batch_size
        self.seed = seed
        self.learning_rate = learning_rate

    def fit(self, X, y=None):
        """Fit the vocabulary and skip-gram weights on the supplied documents."""
        if not callable(self.tokenizer):
            raise ValueError('tokenizer must be callable.')
        for name in ('vector_size', 'window', 'min_count', 'epochs', 'negative_samples', 'batch_size'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f'{name} must be a positive integer.')
        if (not isinstance(self.learning_rate, Real)
                or not np.isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError('learning_rate must be positive and finite.')

        tokenized = [list(self.tokenizer(text)) for text in X]
        counts = Counter(token for document in tokenized for token in document)
        words = [token for token, count in counts.items() if count >= self.min_count]
        vocabulary = {token: index for index, token in enumerate(words)}
        documents = [[vocabulary.get(token, -1) for token in document] for document in tokenized]

        distribution = np.array([counts[token] for token in words], dtype=np.float64) ** 0.75
        if distribution.size:
            distribution /= distribution.sum()
        rng = np.random.default_rng(self.seed)
        initial_scale = 0.5 / self.vector_size
        embeddings = rng.uniform(-initial_scale, initial_scale, (len(words), self.vector_size)).astype(np.float32)
        context_embeddings = np.zeros_like(embeddings)

        loss_history = []
        for _ in range(self.epochs):
            total_loss = 0.0
            n_pairs = 0
            order = rng.permutation(len(documents))
            for centers, positives in _positive_batches(documents, order, self.window, self.batch_size):
                targets = np.empty((len(centers), 1 + self.negative_samples), dtype=np.intp)
                targets[:, 0] = positives
                targets[:, 1:] = rng.choice(len(words), size=targets[:, 1:].shape, p=distribution)
                total_loss += _sgns_step(embeddings, context_embeddings, centers, targets, self.learning_rate)
                n_pairs += len(centers)
            if not n_pairs:
                raise ValueError('Word2Vec found no positive pairs. Check the training text, min_count, and window.')
            loss_history.append(total_loss / n_pairs)

        self.vocabulary_ = vocabulary
        self.embeddings_ = embeddings
        self.context_embeddings_ = context_embeddings
        self.n_pairs_ = n_pairs
        self.loss_history_ = loss_history
        return self

    def transform(self, X):
        """Average fitted embeddings and return zeros for empty or all-OOV text."""
        check_is_fitted(self, ('vocabulary_', 'embeddings_'))
        output = np.zeros((len(X), self.embeddings_.shape[1]), dtype=self.embeddings_.dtype)
        for index, text in enumerate(X):
            token_ids = [self.vocabulary_[token] for token in self.tokenizer(text) if token in self.vocabulary_]
            if token_ids:
                output[index] = self.embeddings_[token_ids].mean(axis=0)
        return output
