---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 2.1 Khảo sát và tiền xử lý văn bản

## Dữ liệu và bài toán

[UIT-ViSFD](https://huggingface.co/datasets/visolex/ViSFD) gồm đánh giá điện thoại tiếng Việt và nhãn cảm xúc theo khía cạnh. Ở đây ta dự báo số sao 1–5 từ văn bản; điểm sao là nhãn đánh giá, không phải nhãn cảm xúc theo khía cạnh. Giữ nguyên phân chia train/dev/test do nguồn cung cấp. Mọi bộ từ vựng và mô hình chỉ học trên train, dev phục vụ lựa chọn, test dành cho đánh giá sau cùng. Dữ liệu tải khi chạy từ revision `7923cbb5dd0ae95d8016828accceb70e4a22daa5`.

```{code-cell} ipython3
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().resolve().parent))
from src.text_preprocessing import load_visfd, clean_text, cleaning_stages
from src.text_representations import fit_bpe, nltk_words, sentences, token_stats
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from itertools import combinations
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

df = load_visfd()
print('Kích thước:', df.shape)
print(pd.crosstab(df['type'], df['n_star']))
```

## Khảo sát độ dài và từ vựng

Khảo sát sử dụng bình luận gốc trên train. Số từ đếm các đơn vị NLTK có chứa chữ hoặc số, còn số ký tự gồm cả dấu câu và khoảng trắng. Mann–Whitney U hai phía so sánh từng cặp lớp, với hiệu chỉnh Holm cho toàn bộ phép thử trên hai cách đo độ dài.

```{code-cell} ipython3
df['clean'] = df['comment'].map(clean_text)
train = df[df['type'] == 'train'].copy()
dev = df[df['type'] == 'dev'].copy()
test = df[df['type'] == 'test'].copy()

train['số từ'] = train.comment.map(lambda text: len(nltk_words(text)))
train['số ký tự'] = train.comment.str.len()
length_columns = ['số từ', 'số ký tự']
display(train.groupby('n_star')[length_columns].describe())
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
length_tests = []
for axis, column in zip(axes, length_columns):
    train.boxplot(column=column, by='n_star', showfliers=False, ax=axis)
    axis.set(xlabel='Số sao', ylabel=column, title=column.capitalize())
    for first, second in combinations(range(1, 6), 2):
        a = train.loc[train.n_star == first, column]
        b = train.loc[train.n_star == second, column]
        u, p = mannwhitneyu(a, b, alternative='two-sided')
        length_tests.append([column, first, second, u, p, u / (len(a) * len(b))])
fig.suptitle('')
fig.tight_layout()
plt.show()
length_tests = pd.DataFrame(length_tests, columns=['độ dài', 'lớp A', 'lớp B', 'U', 'p', 'U/(nA × nB)'])
length_tests['p Holm'] = multipletests(length_tests.p, method='holm')[1]
display(length_tests)
```

Đọc p-value cùng tỷ lệ $U/(n_A n_B)$, với 0,5 tương ứng xác suất xấp xỉ ngang nhau khi so thứ hạng hai mẫu. Một p-value nhỏ vẫn có thể đi cùng khác biệt nhỏ về độ dài.

```{code-cell} ipython3
by_star = {
    label: Counter(word for text in part.comment for word in nltk_words(text))
    for label, part in train.groupby('n_star')
}
top_50_by_star = pd.DataFrame({
    f'{label} sao': [f'{word} ({count})' for word, count in words.most_common(50)]
    for label, words in by_star.items()
}, index=range(1, 51))
ttr_by_star = pd.Series({label: len(words) / words.total() for label, words in by_star.items()}, name='TTR')
display(top_50_by_star)
display(ttr_by_star.to_frame())
counts = sum(by_star.values(), Counter())
ttr = len(counts) / counts.total()
print('TTR toàn tập train:', ttr)
frequencies = sorted(counts.values(), reverse=True)
ranks = np.arange(1, len(frequencies) + 1)
from scipy.stats import linregress
zipf_fit = linregress(np.log10(ranks), np.log10(frequencies))
zipf_slope = zipf_fit.slope
zipf_r2 = zipf_fit.rvalue ** 2
print(f'Zipf log–log: dốc={zipf_slope:.4f}, R²={zipf_r2:.4f}')
plt.loglog(ranks, frequencies, label='Quan sát')
plt.loglog(ranks, 10 ** zipf_fit.intercept * ranks ** zipf_slope, '--', label='OLS log–log')
plt.legend()
plt.xlabel('Hạng'); plt.ylabel('Tần suất'); plt.title('Phân phối Zipf (train)'); plt.show()
```

Các thống kê EDA giữ chữ hoa, chữ thường và dạng Unicode ở nguồn. Hai cách viết tương đương theo Unicode có thể được đếm thành hai kiểu token, còn đầu vào mô hình được chuẩn hóa NFC. TTR bằng số kiểu từ chia số token, nên phụ thuộc kích thước mẫu. Mô hình Zipf $f(r) \propto r^{-\alpha}$ cho đường thẳng với dốc $-\alpha$ trên thang log–log. R² mô tả độ khớp của đường thẳng với các hạng đã quan sát. Hạng có tần suất thấp bị gom thành bậc thang, nên R² cao không đủ để kết luận dữ liệu tuân theo một phân phối lũy thừa.

```{code-cell} ipython3
def draw_cloud(axis, frequencies, seed):
    """Place frequent words without overlapping in the axes rectangle."""
    rng = np.random.default_rng(seed)
    renderer = axis.figure.canvas.get_renderer()
    bounds = axis.get_window_extent(renderer)
    occupied = []
    peak = frequencies.most_common(1)[0][1]
    for word, count in frequencies.most_common(50):
        size = 7 + 25 * np.sqrt(count / peak)
        artist = axis.text(.5, .5, word, fontsize=size, ha='center', va='center',
                           transform=axis.transAxes, color='#1f5673')
        for x, y in [(0.5, 0.5), *rng.uniform(.04, .96, size=(110, 2))]:
            artist.set_position((x, y))
            extent = artist.get_window_extent(renderer).expanded(1.06, 1.10)
            if (bounds.contains(*extent.min) and bounds.contains(*extent.max)
                    and not any(extent.overlaps(box) for box in occupied)):
                occupied.append(extent)
                break
        else:
            artist.remove()

fig, axes = plt.subplots(3, 2, figsize=(11, 9))
for axis, label in zip(axes.flat, by_star):
    axis.set_title(f'{label} sao')
for axis in axes.flat:
    axis.set_axis_off()
fig.tight_layout()
fig.canvas.draw()
for axis, (label, words) in zip(axes.flat, by_star.items()):
    draw_cloud(axis, words, seed=label)
plt.show()
```

## Làm sạch và baseline

Các bước làm sạch gồm chuẩn hóa Unicode NFC, chuyển chữ thường và loại thẻ HTML, URL, mention cùng dấu câu. Văn bản sạch giữ chữ, số, dấu gạch dưới (`_`) và nội dung hashtag. Baseline TF-IDF dùng tokenizer NLTK chung trên văn bản đã làm sạch.

```{code-cell} ipython3
example = '<b>Điện thoại ĐẸP</b> #PinTốt 128 GB, máy A_52 @shop https://example.com'
print(cleaning_stages(example))
print(nltk_words(clean_text(example)))
vectorizer = TfidfVectorizer(tokenizer=nltk_words, token_pattern=None, lowercase=False,
                             ngram_range=(1, 2), min_df=2, max_features=30000)
X_train = vectorizer.fit_transform(train['clean'])
X_dev = vectorizer.transform(dev['clean'])
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, train['n_star'])
print('Kích thước ma trận train:', X_train.shape)
baseline_report = classification_report(dev['n_star'], model.predict(X_dev), zero_division=0)
print(baseline_report)
```

Đây là baseline trên validation, chưa đánh giá test.

## So sánh các bước làm sạch

Đo vốn từ và phân phối độ dài qua từng bước tích lũy trên train. Tỷ lệ vốn từ đổi là kích thước hiệu đối xứng chia cho kích thước hợp của vốn từ ở hai bước liên tiếp. Bảng dùng phương án xóa cả hashtag. Baseline và các so sánh biểu diễn giữ chữ trong hashtag để bảo toàn nội dung.

```{code-cell} ipython3
def audit_stages(text):
    return cleaning_stages(text, drop_hashtags=True)

stages = pd.DataFrame(train['comment'].map(audit_stages).tolist())
rows = []
previous_vocab = None
for name, values in stages.items():
    tokens = [s.split() for s in values]
    lengths = np.array([len(t) for t in tokens])
    vocab = {t for doc in tokens for t in doc}
    change = (len(vocab ^ previous_vocab) / len(vocab | previous_vocab)
              if previous_vocab is not None else 0.0)
    rows.append([name, len(vocab), change, *np.percentile(lengths, [25, 50, 75])])
    previous_vocab = vocab
cleaning_audit = pd.DataFrame(rows, columns=['bước', 'vốn từ', 'tỷ lệ từ vựng đổi', 'Q1 độ dài', 'trung vị', 'Q3 độ dài'])
display(cleaning_audit)

from sklearn.metrics import f1_score
numbers = []
for stage in ('whitespace', 'no_numbers'):
    vector = TfidfVectorizer(tokenizer=nltk_words, token_pattern=None, lowercase=False,
                             ngram_range=(1, 2), min_df=2, max_features=30000)
    xt = vector.fit_transform(stages[stage])
    xv = vector.transform(dev.comment.map(lambda s: audit_stages(s)[stage]))
    pred = LogisticRegression(max_iter=1000).fit(xt, train.n_star).predict(xv)
    numbers.append((stage, f1_score(dev.n_star, pred, average='macro')))
number_ablation = pd.DataFrame(numbers, columns=['xử lý số', 'macro F1 dev'])
display(number_ablation)
```

Trong bảng tích lũy, bỏ dấu câu làm giảm vốn từ rõ nhất. Thử nghiệm bỏ số cho thay đổi nhỏ về macro-F1 trên dev. Các phép so sánh biểu diễn bên dưới giữ số để giữ thông tin như dung lượng và bộ nhớ.

## Tokenization và BPE

NLTK `WordPunctTokenizer` tách theo khoảng trắng và dấu câu, rồi `nltk_words` chỉ giữ token chứa ít nhất một chữ hoặc số Unicode. Từ nhiều âm tiết như “điện thoại” cho hai token `điện` và `thoại`. Dấu gạch dưới được giữ trong token như `a_52`, còn `_` đứng riêng bị lọc. Tách câu dựa trên dấu kết thúc câu trong bình luận gốc. Tách ký tự đếm cả khoảng trắng trong văn bản sạch.

Bảng dùng từ vựng xây dựng trên train để tính tỷ lệ token ngoài từ vựng (OOV) trên dev. BPE cũng chỉ học trên train. Với BPE, OOV đếm các token `[UNK]` sinh ra từ ký tự chưa thấy. Mỗi hàng dùng một đơn vị đếm riêng.

```{code-cell} ipython3
tokenizers = [
    ('khoảng trắng', str.split, 'clean'),
    ('từ NLTK', nltk_words, 'clean'),
    ('câu', sentences, 'comment'),
    ('ký tự', list, 'clean'),
]
token_results = []
for name, fn, col in tokenizers:
    train_docs = [fn(s) for s in train[col]]
    dev_docs = [fn(s) for s in dev[col]]
    vocab = {t for doc in train_docs for t in doc}
    token_results.append([name, *token_stats(dev_docs, vocab)])
bpe = fit_bpe(train.clean)
bpe_docs = [entry.tokens for entry in bpe.encode_batch(dev.clean.tolist())]
token_results.append(['BPE', *token_stats(bpe_docs, bpe.get_vocab(), '[UNK]')])
token_dev = pd.DataFrame(token_results, columns=['đơn vị', 'vốn từ train', 'độ dài TB dev', 'OOV dev'])
display(token_dev)
```

NLTK WordPunct và tách khoảng trắng cho số liệu gần như nhau vì cả hai nhận đầu vào đã bỏ dấu câu. Khi lấy cả câu làm một đơn vị, phần lớn câu trên dev chưa từng xuất hiện nguyên vẹn trên train. OOV thấp của BPE phản ánh khả năng biểu diễn bằng các mảnh nhỏ.

## Stopword: ảnh hưởng lên Naive Bayes

Danh sách stopword thử nghiệm giữ các từ phủ định như “không” và “chưa”. Hai cấu hình dùng cùng unigram và cùng tập train/dev. Mutual information (MI) đo mức phụ thuộc giữa sự hiện diện token và nhãn trên train.

```{code-cell} ipython3
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
stopwords = ['và', 'là', 'của', 'có', 'cho', 'với', 'được', 'thì', 'mà', 'ở', 'tại', 'này', 'đó']
stop_results = []
for name, words in [('giữ', None), ('loại stopword', stopwords)]:
    vector = CountVectorizer(tokenizer=nltk_words, token_pattern=None, lowercase=False,
                             stop_words=words, min_df=2, binary=True)
    xt = vector.fit_transform(train.clean)
    xv = vector.transform(dev.clean)
    mi = mutual_info_classif(xt, train.n_star, discrete_features=True, random_state=42)
    nb = MultinomialNB().fit(xt, train.n_star)
    pred = nb.predict(xv)
    stop_results.append([name, xt.shape[1], mi.mean(), accuracy_score(dev.n_star, pred), f1_score(dev.n_star, pred, average='macro')])
stopword_results = pd.DataFrame(stop_results, columns=['điều kiện', 'vốn từ', 'MI trung bình', 'accuracy dev', 'macro F1 dev'])
display(stopword_results)
```

Với danh sách thử nghiệm, bỏ stopword làm hai chỉ số phân loại thay đổi nhẹ theo hai hướng khác nhau. So sánh này dùng một split dev và một danh sách cụ thể.

Chương tiếp theo trình bày chuẩn hóa hình thái, biểu diễn văn bản và kết quả trên test.
