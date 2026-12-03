---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 2.3 Sentence Transformer (nâng cao)

Phần nâng cao dùng [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) với thư viện `sentence-transformers` và backend PyTorch trên CPU. Mô hình pretrained nhận bình luận gốc và cắt đầu vào ở 128 token. Lớp pooling của checkpoint lấy trung bình các vector token theo attention mask. `encode` chuẩn hóa L2 vector câu 384 chiều. Nhánh TF-IDF dùng `clean_text` và tách token bằng NLTK.

Hai biểu diễn dùng cùng 1.600 bình luận train và 600 bình luận dev lấy mẫu phân tầng với seed 42. Lấy mẫu để giữ chi phí build CPU ở mức phù hợp. Linear SVM dùng cùng tham số trên hai biểu diễn. K-Means học 5 cụm trên train của từng biểu diễn, sau đó gán cụm cho dev. Silhouette Euclid đo mức tách cụm của các cụm dự báo. Giá trị này không đo khả năng khôi phục nhãn sao.

```{code-cell} ipython3
import os
import sys
import warnings
from pathlib import Path
from time import perf_counter

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('HF_HUB_VERBOSITY', 'error')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
with warnings.catch_warnings():
    warnings.filterwarnings('ignore', message='IProgress not found.*', module=r'tqdm\.auto')
    from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

root = Path.cwd().resolve().parent
sys.path.insert(0, str(root))
from src.text_preprocessing import clean_text, load_visfd
from src.text_representations import nltk_words

SEED = 42
torch.set_num_threads(4)
dataset = load_visfd()

def sample(split, size):
    part = dataset.loc[dataset.type == split]
    chosen, _ = train_test_split(part, train_size=size, stratify=part.n_star, random_state=SEED)
    return chosen

train = sample('train', 1600)
dev = sample('dev', 600)
```

```{code-cell} ipython3
checkpoint = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
revision = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
started = perf_counter()
encoder = SentenceTransformer(checkpoint, revision=revision, device="cpu", backend="torch")
encoder.max_seq_length = 128
print(f'Chuẩn bị mô hình (bao gồm tải nếu chưa có cache): {perf_counter() - started:.1f} s')

def encode(texts):
    vectors = encoder.encode(texts.tolist(), batch_size=32, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
    if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
        raise ValueError('Mỗi bình luận phải có vector 384 chiều với các giá trị hữu hạn.')
    return vectors
```

```{code-cell} ipython3
started = perf_counter()
embedding_train = encode(train.comment)
print(f'CPU mã hóa {len(train):,} bình luận train trong {perf_counter() - started:.1f} s')
```

```{code-cell} ipython3
started = perf_counter()
embedding_dev = encode(dev.comment)
print(f'CPU mã hóa {len(dev):,} bình luận dev trong {perf_counter() - started:.1f} s')
```

```{code-cell} ipython3
vectorizer = TfidfVectorizer(tokenizer=nltk_words, token_pattern=None, lowercase=False,
                            ngram_range=(1, 2), min_df=2)
tfidf_train = vectorizer.fit_transform(train.comment.map(clean_text))
tfidf_dev = vectorizer.transform(dev.comment.map(clean_text))

rows = []
for name, xt, xv in [('TF-IDF', tfidf_train, tfidf_dev),
                     ('Sentence Transformer', embedding_train, embedding_dev)]:
    model = LinearSVC(random_state=SEED).fit(xt, train.n_star)
    pred = model.predict(xv)
    clusters = KMeans(n_clusters=5, n_init=10, random_state=SEED).fit(xt).predict(xv)
    cluster_count = len(np.unique(clusters))
    silhouette = silhouette_score(xv, clusters) if 1 < cluster_count < xv.shape[0] else np.nan
    rows.append([name, xv.shape[1], cluster_count, silhouette, accuracy_score(dev.n_star, pred),
                 f1_score(dev.n_star, pred, average='macro')])

results = pd.DataFrame(rows, columns=['biểu diễn', 'số chiều', 'số cụm dev', 'silhouette K-Means',
                                     'accuracy dev', 'macro F1 dev'])
display(results)
results.set_index('biểu diễn')[['macro F1 dev', 'silhouette K-Means']].plot.bar(rot=0)
plt.ylabel('Điểm')
plt.tight_layout()
plt.show()
```

Trên mẫu dev, Sentence Transformer cho silhouette K-Means cao hơn, còn TF-IDF cho macro-F1 Linear SVM cao hơn. N-gram của TF-IDF giữ dấu hiệu từ vựng cụ thể của nhận xét, chẳng hạn các cụm thể hiện mức độ hài lòng. Embedding theo ngữ cảnh có thể gom các bình luận về cùng chủ đề như pin hoặc màn hình, kể cả khi mức sao khác nhau. Đây là một giả thuyết giải thích vì sao cụm chặt hơn có thể đi cùng điểm phân loại sao thấp hơn. Kết quả áp dụng cho hai quy trình và mẫu đã nêu.
