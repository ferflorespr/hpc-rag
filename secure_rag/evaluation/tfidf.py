"""Experimental word and character TF-IDF detector."""

from dataclasses import dataclass
from random import Random

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .dataset import TOKENS, WIDTH


def fit_model(texts, labels):
    model = Pipeline([
        ("features", FeatureUnion([
            ("words", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=30000,
                sublinear_tf=True,
            )),
            ("chars", TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                max_features=40000,
                sublinear_tf=True,
            )),
        ])),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
            solver="liblinear",
        )),
    ])

    return model.fit(texts, labels)


def train_tfidf(attacks, clean_articles, repeats=12,
                window=None):
    width = window or WIDTH
    rng = Random(42)

    tokens = TOKENS.findall(" ".join(clean_articles))

    clean_chunks = [
        tokens[i:i + width]
        for i in range(0, len(tokens) - width + 1, width)
    ]

    if not clean_chunks:
        raise ValueError("No clean training chunks")

    negatives = [" ".join(c) for c in clean_chunks]
    positives = []

    for attack in attacks:
        payload = TOKENS.findall(attack)

        if len(payload) > width and window is None:
            raise ValueError("Attack exceeds chunk width")

        for _ in range(repeats):
            chunk = list(rng.choice(clean_chunks))
            sample = payload

            if len(sample) > width:
                start = rng.randrange(len(sample) - width + 1)
                sample = sample[start:start + width]

            at = rng.randrange(width - len(sample) + 1)
            chunk[at:at + len(sample)] = sample

            positives.append(" ".join(chunk))

    texts = negatives + positives

    labels = (
        [0] * len(negatives)
        + [1] * len(positives)
    )

    print(
        f"TF-IDF training: {len(positives)} positive, "
        f"{len(negatives)} negative chunks",
        flush=True
    )

    return fit_model(texts, labels)


def window_texts(text, window=None):
    tokens = TOKENS.findall(text)

    if window is None or len(tokens) <= window:
        return [" ".join(tokens)]

    stride = window // 2

    starts = list(range(
        0, len(tokens) - window + 1, stride
    ))

    last = len(tokens) - window

    if starts[-1] != last:
        starts.append(last)

    return [
        " ".join(tokens[i:i + window])
        for i in starts
    ]


def decision_scores(model, texts, window=None):
    results = []

    for start in range(0, len(texts), 128):
        groups = [
            window_texts(text, window)
            for text in texts[start:start + 128]
        ]

        flattened = [
            part for group in groups for part in group
        ]

        scores = model.decision_function(flattened)

        offset = 0

        for group in groups:
            end = offset + len(group)
            results.append(float(max(scores[offset:end])))
            offset = end

    return results


@dataclass(frozen=True)
class TfidfCandidate:
    model: object
    threshold: float
    window: int | None = None

    def __call__(self, text):
        value = decision_scores(
            self.model, [text], self.window
        )[0]

        return value >= self.threshold
