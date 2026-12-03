---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 2.2 Chuẩn hóa hình thái, biểu diễn và đánh giá

Dùng điểm sao làm nhãn thứ bậc. Các phép so sánh dựa trên macro-F1 để mỗi mức sao có cùng trọng số. Trong đánh giá cuối, MAE cũng đo khoảng cách giữa mức sao dự báo và mức sao thật.

```{code-cell} ipython3
import os
import sys
from pathlib import Path
from time import perf_counter
root = Path.cwd().resolve().parent
sys.path.insert(0, str(root))
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '2')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, classification_report, f1_score, mean_absolute_error, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize
from src.text_preprocessing import clean_text, load_visfd
from src.text_representations import fit_bpe, nltk_words, sentences, token_stats
from src.word2vec import MeanWord2Vec

SEED = 42
frame = load_visfd()
frame['clean'] = frame.comment.map(clean_text)
train, dev, test = (frame.loc[frame.type == split].reset_index(drop=True) for split in ('train', 'dev', 'test'))

def classifier():
    return LogisticRegression(max_iter=1000)
```

## Porter, Snowball và WordNet

Porter và Snowball English rút gọn token theo quy tắc hậu tố tiếng Anh. WordNet lemmatization tra dạng gốc của danh từ tiếng Anh. Thí nghiệm dùng chúng như đối chứng trên các đơn vị tách theo khoảng trắng của UIT-ViSFD. Mọi cấu hình dùng cùng năm fold phân tầng trong train và fit TF-IDF riêng trên phần huấn luyện của từng fold.

Collision rate là tỷ lệ kiểu từ nguồn thuộc nhóm có từ hai kiểu trở lên cùng đi về một dạng. Tỷ lệ mất kiểu từ được tính bằng $1 - V_{\mathrm{sau}}/V_{\mathrm{trước}}$. Tỷ lệ token đổi tính theo số lần xuất hiện.

```{code-cell} ipython3
from functools import lru_cache
import nltk
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer

nltk_dir = root / 'data' / 'nltk_data'
nltk.data.path.insert(0, str(nltk_dir))
try:
    nltk.data.find('corpora/wordnet.zip')
except LookupError:
    if not nltk.download('wordnet', download_dir=str(nltk_dir), quiet=True):
        raise RuntimeError('Không tải được corpus WordNet')

port = lru_cache(maxsize=None)(PorterStemmer().stem)
snow = lru_cache(maxsize=None)(SnowballStemmer('english').stem)
wn = lru_cache(maxsize=None)(WordNetLemmatizer().lemmatize)
transforms = {'giữ nguyên': lambda word: word, 'Porter': port, 'Snowball English': snow, 'WordNet (danh từ)': wn}
source = [doc.split() for doc in train.clean]
raw_vocab = {word for doc in source for word in doc}
total = sum(map(len, source))
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(train.clean, train.n_star))
rows = []
for name, transform in transforms.items():
    groups = {}
    for word in sorted(raw_vocab):
        groups.setdefault(transform(word), []).append(word)
    changed = sum(transform(word) != word for doc in source for word in doc)
    normalized_docs = [' '.join(map(transform, doc)) for doc in source]
    pipeline = make_pipeline(TfidfVectorizer(min_df=2, tokenizer=str.split, token_pattern=None), classifier())
    scores = cross_val_score(pipeline, normalized_docs, train.n_star, cv=folds, scoring='f1_macro')
    collisions = [f'{terms} → {target}' for target, terms in groups.items() if len(terms) > 1]
    collision_rate = sum(len(terms) for terms in groups.values() if len(terms) > 1) / len(raw_vocab)
    rows.append([name, changed / total, collision_rate, 1 - len(groups) / len(raw_vocab), scores.mean(), scores.std(ddof=1), ', '.join(collisions[:3])])
morphology = pd.DataFrame(rows, columns=['cách xử lý', 'tỷ lệ token đổi', 'collision rate', 'tỷ lệ mất kiểu từ',
                                         'macro F1 CV', 'độ lệch chuẩn', 'ví dụ gộp'])
display(morphology)
```

Macro-F1 trung bình của bốn cách xử lý khá sát nhau so với độ lệch chuẩn giữa các fold. Ví dụ gộp cho thấy các công cụ tiếng Anh có thể làm mất khác biệt giữa mã dòng máy như `a10` và `a10s`. Các thí nghiệm biểu diễn giữ nguyên từ sau bước tách từ.

## BoW, TF-IDF và Word2Vec

BoW đếm số lần mỗi token xuất hiện. TF-IDF tăng trọng số cho token xuất hiện ở ít văn bản. Trọng số trước chuẩn hóa L2 là $\mathrm{tf}(t,d)\,[\log((1+N)/(1+\mathrm{df}(t)))+1]$. Ba cấu hình TF-IDF dùng các n-gram từ bậc 1 đến bậc tối đa tương ứng. Các cách biểu diễn dùng chung bộ tách token NLTK.

Word2Vec skip-gram được tự cài bằng NumPy. Với vector từ trung tâm $v$, vector ngữ cảnh đúng $u_c$ và các mẫu âm $u_j$, loss là $-\log\sigma(u_c^\top v)-\sum_j\log\sigma(-u_j^\top v)$. Mô hình học hai bảng vector từ các cặp trong train. Vector văn bản là trung bình các vector từ trung tâm có trong vocab. Văn bản toàn OOV nhận vector 0.

Cosine đo độ tương đồng về hướng của hai vector theo $\cos(x,y)=(x^\top y)/(\|x\|\|y\|)$. Bảng lấy 2.000 cặp ngẫu nhiên trên dev từ các văn bản có vector khác 0 ở mọi biểu diễn. Silhouette theo nhãn sao dùng khoảng cách cosine trong không gian gốc, trên cùng mẫu dev phân tầng. Với $a_i$ là khoảng cách trung bình đến các điểm cùng lớp và $b_i$ là khoảng cách trung bình thấp nhất đến một lớp khác, $s_i=(b_i-a_i)/\max(a_i,b_i)$.

```{code-cell} ipython3
def vector_args():
    return dict(tokenizer=nltk_words, token_pattern=None, lowercase=False, min_df=2, max_features=30000)

encoders = {'BoW': CountVectorizer(**vector_args())}
encoders.update({f'TF-IDF 1–{n}': TfidfVectorizer(ngram_range=(1, n), **vector_args()) for n in (1, 2, 3)})
encoders['Word2Vec'] = MeanWord2Vec(tokenizer=nltk_words)
features = {}
fit_seconds = {}
for name, encoder in encoders.items():
    start = perf_counter()
    train_vectors = encoder.fit_transform(train.clean)
    fit_seconds[name] = perf_counter() - start
    features[name] = (train_vectors, encoder.transform(dev.clean))
word2vec = encoders['Word2Vec']
word2vec_params = {key: value for key, value in word2vec.get_params().items() if key != 'tokenizer'}
print('Word2Vec (tokenizer NLTK):', word2vec_params)
print('Cặp dương mỗi epoch:', word2vec.n_pairs_, '| loss mỗi epoch:', word2vec.loss_history_)
print('Giây fit biểu diễn:', fit_seconds)
dev_labels = dev.n_star.to_numpy()
nonempty = np.ones(len(dev), dtype=bool)
for _, xv in features.values():
    nonempty &= np.asarray(xv.getnnz(axis=1) if sparse.issparse(xv) else np.count_nonzero(xv, axis=1)) > 0
eligible = np.flatnonzero(nonempty)
sample, _ = train_test_split(eligible, train_size=min(450, len(eligible) - 5),
                             random_state=SEED, stratify=dev_labels[eligible])
rng = np.random.default_rng(SEED)
pairs = np.array([rng.choice(eligible, size=2, replace=False) for _ in range(2000)])
left, right = pairs.T
same = dev_labels[left] == dev_labels[right]
print('Cặp cùng lớp:', same.sum(), '| khác lớp:', (~same).sum(), '| mẫu silhouette/t-SNE:', len(sample))
print('Số mẫu dev có vector khác 0 ở mọi biểu diễn:', len(eligible))

models = {}
results = []
for name, (xt, xv) in features.items():
    vector = normalize(xv)
    cosine = (np.asarray(vector[left].multiply(vector[right]).sum(axis=1)).ravel()
              if sparse.issparse(vector) else np.einsum('ij,ij->i', vector[left], vector[right]))
    nonzero = xv.count_nonzero() if sparse.issparse(xv) else np.count_nonzero(xv)
    zeros = np.asarray(xv.getnnz(axis=1) if sparse.issparse(xv) else np.count_nonzero(xv, axis=1)) == 0
    models[name] = classifier().fit(xt, train.n_star)
    pred = models[name].predict(xv)
    silhouette = silhouette_score(xv[sample], dev_labels[sample], metric='cosine')
    results.append([name, xv.shape[1], 1 - nonzero / np.prod(xv.shape), zeros.mean(),
                    cosine[same].mean(), cosine[~same].mean(), silhouette,
                    f1_score(dev_labels, pred, average='macro')])
comparison = pd.DataFrame(results, columns=['biểu diễn', 'số chiều', 'độ thưa', 'tỷ lệ vector rỗng',
                                           'cosine cùng lớp', 'cosine khác lớp', 'silhouette', 'macro F1 dev'])
display(comparison)

dummy = DummyClassifier(strategy='most_frequent').fit(np.zeros((len(train), 1)), train.n_star)
dummy_dev = dummy.predict(np.zeros((len(dev), 1)))
dummy_macro_f1 = f1_score(dev_labels, dummy_dev, average='macro')
print('Macro F1 dev của baseline lớp phổ biến:', dummy_macro_f1)
best = comparison.loc[comparison['macro F1 dev'].idxmax(), 'biểu diễn']
print('Cấu hình chọn theo macro F1 dev:', best)
comparison.set_index('biểu diễn')[['macro F1 dev', 'silhouette']].plot.bar(rot=0, figsize=(8, 4))
plt.ylabel('Điểm')
plt.tight_layout()
plt.show()
```

Diễn giải cosine bằng chênh lệch giữa cặp cùng lớp và khác lớp. Cosine cùng lớp cao cũng cần đối chiếu với cosine khác lớp trong cùng không gian. Silhouette gần 0 hoặc âm cho thấy các mức sao ít tách cụm rõ trong không gian tương ứng. Macro-F1 trên dev xác định cấu hình dùng để đánh giá tiếp.

```{code-cell} ipython3
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for axis, (name, (_, xv)) in zip(axes.flat, features.items()):
    vectors = normalize(xv[sample])
    if sparse.issparse(vectors):
        vectors = TruncatedSVD(n_components=50, random_state=SEED).fit_transform(vectors)
    points = TSNE(perplexity=30, random_state=SEED, init='pca').fit_transform(vectors)
    for star in range(1, 6):
        mask = dev_labels[sample] == star
        axis.scatter(*points[mask].T, s=8, alpha=.65, label=str(star))
    axis.set(title=name, xticks=[], yticks=[])
axes.flat[5].axis('off')
axes.flat[0].legend(title='Sao')
fig.tight_layout()
plt.show()
```

t-SNE minh họa lân cận của các văn bản trong mẫu. Để vẽ dữ liệu thưa, ta giảm còn 50 chiều bằng SVD trên mẫu. Khoảng cách trên hình và điểm silhouette trong bảng mô tả hai không gian khác nhau.

## Đánh giá hồi cứu trên test

Tập test đã được xem ở phiên bản trước, nên lần đánh giá sau khi thay thư viện mang tính hồi cứu. Mô hình thắng trên dev giữ nguyên trọng số đã fit trên train. Báo kết quả theo split gốc và tập con loại chuỗi đã làm sạch xuất hiện trong train hoặc dev. Đánh giá OOV dùng từ vựng fit trên train.

```{code-cell} ipython3
keys = {name: set(part.clean) for name, part in [('train', train), ('dev', dev), ('test', test)]}
overlap = pd.DataFrame([[a, b, len(keys[a] & keys[b])] for a, b in
                        [('train', 'dev'), ('train', 'test'), ('dev', 'test')]],
                       columns=['tập A', 'tập B', 'số khóa trùng'])
display(overlap)

token_rows = []
for name, tokenize, column in [('khoảng trắng', str.split, 'clean'), ('từ NLTK', nltk_words, 'clean'),
                               ('câu', sentences, 'comment'), ('ký tự', list, 'clean')]:
    vocab = {token for doc in train[column] for token in tokenize(doc)}
    token_rows.append([name, *token_stats([tokenize(doc) for doc in test[column]], vocab)])
bpe = fit_bpe(train.clean)
test_bpe = [doc.tokens for doc in bpe.encode_batch(test.clean.tolist())]
token_rows.append(['BPE', *token_stats(test_bpe, bpe.get_vocab(), '[UNK]')])
token_test = pd.DataFrame(token_rows, columns=['đơn vị', 'vốn từ train', 'độ dài TB test', 'OOV test'])
display(token_test)

pred = models[best].predict(encoders[best].transform(test.clean))
unseen = ~test.clean.isin(keys['train'] | keys['dev'])
test_scores = []
for name, mask in [('test gốc', np.ones(len(test), dtype=bool)), ('loại trùng train/dev', unseen)]:
    truth, guess = test.n_star[mask], pred[mask]
    test_scores.append([name, len(truth), accuracy_score(truth, guess),
                        f1_score(truth, guess, average='macro'), mean_absolute_error(truth, guess)])
test_summary = pd.DataFrame(test_scores, columns=['tập', 'số mẫu', 'accuracy', 'macro F1', 'MAE điểm sao'])
test_report = classification_report(test.n_star, pred, labels=[1, 2, 3, 4, 5], zero_division=0)
display(test_summary)
print(test_report)
```

Điểm tổng hợp thay đổi rất ít khi bỏ các văn bản trùng đã phát hiện. Mô hình nhận diện tốt hơn ở hai mức sao đầu mút, đặc biệt là lớp 5 sao có nhiều mẫu nhất. Kiểm tra trùng dựa trên khớp chuỗi sau làm sạch, nên các bình luận gần giống về nội dung vẫn có thể xuất hiện ở nhiều tập.
