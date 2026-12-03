import unittest

import numpy as np
from src.text_representations import fit_bpe, token_stats


class TextRepresentationTests(unittest.TestCase):
    def test_oov_uses_token_count_and_has_no_rate_without_tokens(self):
        size, length, oov = token_stats([['a', 'b', 'b'], []], {'a'})
        self.assertEqual((size, length), (1, 1.5))
        self.assertAlmostEqual(oov, 2 / 3)
        self.assertTrue(np.isnan(token_stats([[]], {'a'})[2]))

    def test_bpe_unknown_token_is_counted_as_oov(self):
        bpe = fit_bpe(['a a', 'b b'])
        tokens = bpe.encode('é').tokens
        _, _, oov = token_stats([tokens], bpe.get_vocab(), '[UNK]')
        self.assertEqual(oov, 1)
