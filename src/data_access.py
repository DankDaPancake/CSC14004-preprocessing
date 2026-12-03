"""Tải sales.csv bằng Kaggle CLI mà không lưu thông tin đăng nhập trong repo."""

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


SALES_SHA256 = "081d539f50d41f202edfb064a2cf218d44e3ac1429c6c34fd1869ae060aa882d"


def _check_hash(path: Path, expected_sha256: str) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"SHA-256 không khớp tại {path}; kiểm tra phiên bản và kiểu xuống dòng")


def ensure_datathon_sales(data_dir: Path, expected_sha256: str = SALES_SHA256) -> Path:
    """Dùng file đã xác minh hoặc tải bản Kaggle vào thư mục tạm riêng."""
    data_dir = Path(data_dir)
    destination = data_dir / "sales.csv"
    if destination.exists():
        _check_hash(destination, expected_sha256)
        return destination
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kaggle-download-", dir=data_dir) as folder:
        staging = Path(folder)
        command = [sys.executable, "-m", "kaggle", "competitions", "download",
                   "datathon-2026-round-1", "-f", "sales.csv", "-p", str(staging), "--unzip"]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError):
            raise RuntimeError(
                "Không tải được sales.csv: kiểm tra cài đặt Kaggle, xác thực và điều khoản cuộc thi"
            ) from None
        downloaded = staging / "sales.csv"
        if not downloaded.is_file():
            raise RuntimeError("Kaggle không trả về sales.csv tại thư mục tải")
        _check_hash(downloaded, expected_sha256)
        with downloaded.open("rb") as source, destination.open("xb") as target:
            shutil.copyfileobj(source, target)
    return destination
