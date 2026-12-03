"""Data loading and basic cleaning for Vietnamese product reviews."""
import hashlib
import html
import re
import tempfile
import unicodedata
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

VISFD_URL = "https://huggingface.co/datasets/visolex/ViSFD/resolve/7923cbb5dd0ae95d8016828accceb70e4a22daa5/ViSFD.csv"
VISFD_SHA256 = "ad199416688961e67c22542dd741171932d86f6c7ef067af4ae3a2d01908fc22"
VISFD_CACHE = Path(__file__).resolve().parents[1] / "data" / "raw" / "ViSFD.csv"


def ensure_visfd(destination: Path = VISFD_CACHE, expected_sha256: str = VISFD_SHA256) -> Path:
    """Reuse a verified copy or publish a verified download to the cache."""
    destination = Path(destination)
    if destination.is_file():
        content = destination.read_bytes()
    else:
        with urlopen(VISFD_URL, timeout=30) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("SHA-256 của ViSFD.csv không khớp với revision đã ghim")
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
        staging = Path(handle.name)
        try:
            with handle:
                handle.write(content)
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)
    return destination


def cleaning_stages(text, *, drop_hashtags=False):
    stages = {'raw': str(text)}
    stages['unicode'] = unicodedata.normalize('NFC', html.unescape(stages['raw']))
    stages['lowercase'] = stages['unicode'].lower()
    stages['html'] = re.sub(r'<[^>]*>', ' ', stages['lowercase'])
    stages['url'] = re.sub(r'https?://\S+|www\.\S+', ' ', stages['html'])
    stages['mention'] = re.sub(r'@\w+', ' ', stages['url'])
    if drop_hashtags:
        stages['hashtag'] = re.sub(r'#\w+', ' ', stages['mention']).replace('#', '')
    else:
        stages['hashtag'] = stages['mention'].replace('#', '')
    stages['punctuation'] = re.sub(r'[^\w\s]', ' ', stages['hashtag'])
    words = stages['punctuation'].split()
    stages['whitespace'] = ' '.join(words)
    stages['no_numbers'] = ' '.join(word for word in words if not word.isdecimal())
    return stages


def clean_text(text):
    return cleaning_stages(text)['whitespace']


def load_visfd(source=VISFD_URL):
    frame = pd.read_csv(ensure_visfd() if source == VISFD_URL else source)
    required = {'comment', 'n_star', 'type'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(frame.columns))}')
    frame = frame.dropna(subset=['comment', 'n_star', 'type']).copy()
    frame['n_star'] = pd.to_numeric(frame['n_star'], errors='raise').astype(int)
    if not frame['n_star'].between(1, 5).all():
        raise ValueError('Star ratings must be between 1 and 5')
    return frame
