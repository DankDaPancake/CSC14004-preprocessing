import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
from urllib.error import URLError

from src.text_preprocessing import clean_text, load_visfd, cleaning_stages, ensure_visfd
from src.text_representations import nltk_words, token_stats


class TextPreprocessingTests(unittest.TestCase):
    def test_nltk_words_preserves_diacritics_and_model_codes(self):
        text = 'Điện thoại, máy A_52! 128 GB… _'
        self.assertEqual(nltk_words(text), ['Điện', 'thoại', 'máy', 'A_52', '128', 'GB'])
        self.assertEqual(nltk_words(clean_text(text)), ['điện', 'thoại', 'máy', 'a_52', '128', 'gb'])

    def test_nltk_words_returns_empty_list_without_letters_or_digits(self):
        for text in ('', ' \t ... _ 😊'):
            with self.subTest(text=text):
                self.assertEqual(nltk_words(text), [])

    def test_nltk_dev_oov_uses_training_vocabulary(self):
        train_docs = [nltk_words('điện thoại, đẹp'), nltk_words('máy đẹp')]
        dev_docs = [nltk_words('máy mới, mới'), nltk_words('!')]
        vocab = {word for document in train_docs for word in document}
        self.assertEqual(vocab, {'điện', 'thoại', 'đẹp', 'máy'})
        self.assertEqual(token_stats(dev_docs, vocab), (4, 1.5, 2 / 3))

    def test_visfd_cache_only_reuses_verified_content(self):
        payload = b'comment,n_star,type\na,5,train\n'
        with TemporaryDirectory() as directory:
            target = Path(directory) / 'ViSFD.csv'
            digest = hashlib.sha256(payload).hexdigest()
            with patch('src.text_preprocessing.urlopen') as opener:
                response = opener.return_value.__enter__.return_value
                opener.side_effect = URLError('offline')
                with self.assertRaises(URLError):
                    ensure_visfd(target, digest)
                self.assertFalse(target.exists())
                opener.side_effect = None
                response.read.return_value = b'wrong'
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    ensure_visfd(target, digest)
                self.assertFalse(target.exists())
                response.read.return_value = payload
                self.assertEqual(ensure_visfd(target, digest).read_bytes(), payload)
                opener.reset_mock()
                self.assertEqual(ensure_visfd(target, digest), target)
                opener.assert_not_called()
                target.write_bytes(b'corrupt cache')
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    ensure_visfd(target, digest)
                opener.assert_not_called()

    def test_audit_matches_cleaner_and_can_remove_standalone_numbers(self):
        stages = cleaning_stages('<b>ĐẸP</b> usb 123 #Tốt @shop https://example.com a52')
        self.assertEqual(stages['whitespace'], 'đẹp usb 123 tốt a52')
        self.assertEqual(stages['no_numbers'], 'đẹp usb tốt a52')
        self.assertIn('@shop', stages['url'])
        self.assertNotIn('@shop', stages['mention'])
        self.assertEqual(cleaning_stages('#Tốt Không đẹp', drop_hashtags=True)['whitespace'], 'không đẹp')
        self.assertEqual(clean_text(' <b></b> @shop '), '')

    def test_clean_preserves_vietnamese_and_hashtag_content(self):
        self.assertEqual(clean_text('<b>ĐẸP</b> @shop https://example.com #Tốt 123'), 'đẹp tốt 123')

    def test_loading_rejects_missing_columns(self):
        import io
        with self.assertRaisesRegex(ValueError, 'columns'):
            load_visfd(io.StringIO('comment\na\n'))
