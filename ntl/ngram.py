"""CPU char 1-4gram member trained on external rows + train.csv. Measured proxy (project docs): external-only reaches
0.29/0.36/0.39/0.44 balanced accuracy at 500/1.5k/3k/6k rows per class (no plateau); train-only CV is 0.28."""
import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier

from .config import K


def fit_predict(ext_text, ext_y, tr_text, tr_y, te_text, w_train: float = 10.0, alpha: float = 1e-6) -> np.ndarray:
    """Hashed case-sensitive char 1-4grams (typography kept), sublinear TF-IDF, modified-huber SGD with balanced
    classes. train.csv rows get weight w_train (they match the host format; external rows do not). alpha untuned."""
    hv = HashingVectorizer(analyzer="char", ngram_range=(1, 4), n_features=2 ** 21, lowercase=False,
                           alternate_sign=False, norm=None, dtype=np.float32)
    texts = list(ext_text) + list(tr_text)
    X = hv.transform(texts)
    tf = TfidfTransformer(sublinear_tf=True).fit(X)
    X = tf.transform(X)
    y = np.r_[np.asarray(ext_y, int), np.asarray(tr_y, int)]
    w = np.r_[np.ones(len(ext_y)), np.full(len(tr_y), w_train)]
    clf = SGDClassifier(loss="modified_huber", alpha=alpha, class_weight="balanced", n_jobs=-1, random_state=0,
                        max_iter=30, tol=1e-4).fit(X, y, sample_weight=w)
    p = np.full((len(te_text), K), 1e-6, np.float32)
    p[:, clf.classes_] = clf.predict_proba(tf.transform(hv.transform(list(te_text))))
    return p / p.sum(1, keepdims=True)
