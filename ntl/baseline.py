"""Fast CPU baseline (char+word TF-IDF -> linear SVM). It is the sanity check for the CV harness and a weak ensemble member."""
import numpy as np
from scipy.special import softmax
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from .config import K


def fit_predict(train_text, y_train, test_text, C: float = 0.5, temp: float = 5.0) -> np.ndarray:
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=300_000, lowercase=False)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=200_000,
                           token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False)
    Xtr = hstack([char.fit_transform(train_text), word.fit_transform(train_text)]).tocsr()
    Xte = hstack([char.transform(test_text), word.transform(test_text)]).tocsr()
    clf = LinearSVC(C=C, class_weight="balanced").fit(Xtr, y_train)
    dec = np.full((Xte.shape[0], K), -10.0)
    dec[:, clf.classes_] = clf.decision_function(Xte)
    return softmax(dec * temp, axis=1)
