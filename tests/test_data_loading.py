import tempfile
import unittest
from pathlib import Path

from src.data_loading import load_datathon_sales


class SalesLoadingTests(unittest.TestCase):
    def test_sorts_dates_and_preserves_missing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "sales.csv").write_text(
                "Date,Revenue,COGS\n2020-01-02,,3\n2020-01-01,5,2\n",
                encoding="utf-8",
            )
            data = load_datathon_sales(Path(directory))
            self.assertEqual(data.Date.dt.strftime("%Y-%m-%d").tolist(),
                             ["2020-01-01", "2020-01-02"])
            self.assertTrue(data.Revenue.isna().iloc[1])

    def test_rejects_duplicate_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "sales.csv").write_text(
                "Date,Revenue,COGS\n2020-01-01,5,2\n2020-01-01,4,1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "trùng"):
                load_datathon_sales(Path(directory))


if __name__ == "__main__":
    unittest.main()
