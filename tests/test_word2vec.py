import math
import unittest

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.word2vec import MeanWord2Vec, _sgns_step


class MeanWord2VecTests(unittest.TestCase):
    def test_transform_requires_fit(self):
        with self.assertRaises(NotFittedError):
            MeanWord2Vec(str.split).transform(['máy đẹp'])

    def test_same_seed_reproduces_embeddings_and_finite_epoch_loss(self):
        documents = ['máy đẹp', 'máy tốt', 'máy đẹp và tốt']
        model = MeanWord2Vec(str.split, vector_size=8, min_count=1, epochs=3, batch_size=3)
        repeated = clone(model).fit(documents)
        model.fit(documents)

        np.testing.assert_array_equal(model.embeddings_, repeated.embeddings_)
        np.testing.assert_array_equal(model.context_embeddings_, repeated.context_embeddings_)
        np.testing.assert_array_equal(model.loss_history_, repeated.loss_history_)
        self.assertEqual(len(model.loss_history_), 3)
        self.assertTrue(np.isfinite(model.loss_history_).all())
        self.assertGreater(np.linalg.norm(model.transform(['máy đẹp'])[0]), 0)

    def test_fit_counts_ordered_pairs_within_each_document_and_token_window(self):
        documents = ['a rare b', 'a a b', 'b']
        model = MeanWord2Vec(str.split, window=1, epochs=1, batch_size=3).fit(documents)

        self.assertEqual(set(model.vocabulary_), {'a', 'b'})
        # The middle document contributes two a→a occurrences and a→b, b→a.
        self.assertEqual(model.n_pairs_, 4)

    def test_transform_averages_known_occurrences_without_changing_fitted_state(self):
        model = MeanWord2Vec(str.split, vector_size=8).fit(['a a b', 'a b b'])
        vocabulary = model.vocabulary_.copy()
        embeddings = model.embeddings_.copy()
        contexts = model.context_embeddings_.copy()
        losses = model.loss_history_.copy()

        encoded = model.transform(['a a b dev_only', '', 'dev_only'])

        expected = (2 * embeddings[vocabulary['a']] + embeddings[vocabulary['b']]) / 3
        np.testing.assert_allclose(encoded[0], expected)
        np.testing.assert_array_equal(encoded[1:], np.zeros((2, 8)))
        self.assertEqual(model.transform([]).shape, (0, 8))
        self.assertEqual(model.vocabulary_, vocabulary)
        np.testing.assert_array_equal(model.embeddings_, embeddings)
        np.testing.assert_array_equal(model.context_embeddings_, contexts)
        self.assertEqual(model.loss_history_, losses)

    def test_fit_reports_when_no_training_pairs_exist(self):
        for documents in ([], ['a', 'b', 'a', 'b'], ['a b', 'c d']):
            with self.subTest(documents=documents):
                with self.assertRaisesRegex(ValueError, 'no positive pairs'):
                    MeanWord2Vec(str.split).fit(documents)

    def test_repeated_tokens_can_form_pairs_in_a_single_token_vocabulary(self):
        model = MeanWord2Vec(str.split, epochs=1).fit(['a a'])

        self.assertEqual(model.n_pairs_, 2)
        self.assertTrue(np.isfinite(model.loss_history_).all())


class SkipGramGradientTests(unittest.TestCase):
    def test_step_accumulates_repeated_center_and_context_ids(self):
        embeddings = np.array([[0.2, -0.1], [0.3, 0.4], [-0.6, 0.2]])
        contexts = np.array([[-0.2, 0.5], [0.4, 0.1], [0.1, -0.3]])
        centers = np.array([0, 0, 1])
        targets = np.array([[1, 2, 2], [2, 1, 2], [0, 0, 0]])
        learning_rate = 0.2

        def objective(inputs, outputs):
            loss = 0.0
            for center, (positive, *negatives) in zip(centers, targets):
                loss += math.log1p(math.exp(-float(inputs[center] @ outputs[positive])))
                for negative in negatives:
                    loss += math.log1p(math.exp(float(inputs[center] @ outputs[negative])))
            return loss / len(centers)

        step = 1e-6
        gradients = [np.zeros_like(embeddings), np.zeros_like(contexts)]
        for matrix, gradient in zip((embeddings, contexts), gradients):
            for index in np.ndindex(matrix.shape):
                original = matrix[index]
                matrix[index] = original + step
                plus = objective(embeddings, contexts)
                matrix[index] = original - step
                minus = objective(embeddings, contexts)
                matrix[index] = original
                gradient[index] = (plus - minus) / (2 * step)

        expected_loss = objective(embeddings, contexts)
        expected_embeddings = embeddings - learning_rate * gradients[0]
        expected_contexts = contexts - learning_rate * gradients[1]
        loss = _sgns_step(embeddings, contexts, centers, targets, learning_rate)

        self.assertAlmostEqual(loss / len(centers), expected_loss)
        np.testing.assert_allclose(embeddings, expected_embeddings, atol=1e-9)
        np.testing.assert_allclose(contexts, expected_contexts, atol=1e-9)
