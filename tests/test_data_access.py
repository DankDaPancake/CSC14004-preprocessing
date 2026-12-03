import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_access import ensure_datathon_sales


class DataAccessTests(unittest.TestCase):
    def setUp(self):
        self.content = b"Date,Revenue,COGS\n2020-01-01,10,3\n"
        self.digest = hashlib.sha256(self.content).hexdigest()

    def test_kaggle_cli_starts_in_project_environment(self):
        result = subprocess.run([sys.executable, "-m", "kaggle", "--version"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, "Kaggle CLI khong khoi dong duoc")

    def test_uses_verified_local_file_without_network(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sales.csv"
            path.write_bytes(self.content)
            with patch("src.data_access.subprocess.run") as run:
                self.assertEqual(ensure_datathon_sales(Path(root), self.digest), path)
                run.assert_not_called()

    def test_rejects_unexpected_existing_file_without_overwriting(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sales.csv"
            path.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ensure_datathon_sales(Path(root), self.digest)
            self.assertEqual(path.read_bytes(), b"different")

    def test_downloads_to_staging_and_verifies_before_publishing(self):
        with tempfile.TemporaryDirectory() as root:
            def fake_run(command, **kwargs):
                staging = Path(command[command.index("-p") + 1])
                (staging / "sales.csv").write_bytes(self.content)
                (staging / "aux.zip").touch()
                return subprocess.CompletedProcess(command, 0)
            with patch("src.data_access.subprocess.run", side_effect=fake_run):
                path = ensure_datathon_sales(Path(root), self.digest)
            self.assertEqual(path.read_bytes(), self.content)
            self.assertEqual(list(Path(root).glob(".kaggle-download-*")), [])

    def test_failed_authentication_does_not_expose_cli_stderr(self):
        with tempfile.TemporaryDirectory() as root:
            failure = subprocess.CalledProcessError(1, "kaggle", stderr="sensitive text")
            with patch("src.data_access.subprocess.run", side_effect=failure):
                with self.assertRaises(RuntimeError) as error:
                    ensure_datathon_sales(Path(root), self.digest)
            self.assertNotIn("sensitive text", str(error.exception))
            self.assertFalse((Path(root) / "sales.csv").exists())
            self.assertEqual(list(Path(root).glob(".kaggle-download-*")), [])

    def test_does_not_publish_download_with_wrong_checksum(self):
        with tempfile.TemporaryDirectory() as root:
            def fake_run(command, **kwargs):
                (Path(command[command.index("-p") + 1]) / "sales.csv").write_bytes(b"wrong")
                return subprocess.CompletedProcess(command, 0)
            with patch("src.data_access.subprocess.run", side_effect=fake_run):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    ensure_datathon_sales(Path(root), self.digest)
            self.assertFalse((Path(root) / "sales.csv").exists())
            self.assertEqual(list(Path(root).glob(".kaggle-download-*")), [])


if __name__ == "__main__":
    unittest.main()
