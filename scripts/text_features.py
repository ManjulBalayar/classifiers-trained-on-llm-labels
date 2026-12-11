"""TF-IDF settings shared by the feature check and the baselines."""

from sklearn.feature_extraction.text import TfidfVectorizer

NGRAM_RANGE = (1, 2)
MIN_DF = 2


def make_vectorizer():
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=NGRAM_RANGE,
        min_df=MIN_DF,
        sublinear_tf=True,
    )
