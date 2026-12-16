"""Experimental local word scores. No access to row metadata during prediction."""
from collections import Counter
from dataclasses import dataclass
from itertools import islice
import json
from math import log, nextafter, inf
from random import Random
import re
import unicodedata

from . import sources
from .dataset import ROOT, TOKENS, WIDTH, papers

SPAN = 16
WORDS = re.compile(r"[^\W\d_]+")


def words(text):
    return WORDS.findall(unicodedata.normalize("NFKC", text).casefold())


def bigrams(text):
    tokens = words(text)
    return [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


def term_weights(pos, neg):
    if not pos or not neg:
        return {}

    scale = neg.total() / pos.total()
    weights = {}

    for term, count in pos.items():
        value = log(count * scale / (neg[term] + 1))
        if value > 0:
            weights[term] = round(value, 6)

    return weights


def fit(positives, negatives, *, word_bigrams=False):
    positives = list(positives)
    negatives = list(negatives)

    pos = Counter(t for text in positives for t in words(text))
    neg = Counter(t for text in negatives for t in words(text))

    if not pos or not neg:
        raise ValueError("Both training classes must contain words")

    weights = term_weights(pos, neg)

    if word_bigrams:
        pos_bi = Counter(
            t for text in positives for t in bigrams(text)
        )
        neg_bi = Counter(
            t for text in negatives for t in bigrams(text)
        )

        weights.update(term_weights(pos_bi, neg_bi))

    return weights


def score(text, weights, *, word_bigrams=False):
    active = {}
    best = 0.0
    previous = None

    for i, token in enumerate(words(text)):
        hits = []

        if token in weights:
            hits.append((token, i))

        if word_bigrams and previous is not None:
            pair = f"{previous} {token}"

            if pair in weights:
                hits.append((pair, i - 1))

        previous = token

        if hits:
            active = {
                term: j for term, j in active.items()
                if j > i - SPAN
            }

            for term, position in hits:
                active[term] = position

            best = max(
                best,
                sum(weights[term] for term in active)
            )

    return best


@dataclass(frozen=True)
class Candidate:
    weights: dict
    threshold: float
    word_bigrams: bool = False

    def __call__(self, text):
        return score(
            text, self.weights,
            word_bigrams=self.word_bigrams
        ) >= self.threshold


def calibrate(positive_scores, clean_scores, max_fpr=0.005):
    """Highest recall under a configurable development FPR cap, ties favor higher cutoff."""
    if not clean_scores or not positive_scores:
        raise ValueError("Missing development examples")
    if not 0 <= max_fpr < 1:
        raise ValueError("max_fpr must be in [0, 1)")
    allowed = int(len(clean_scores) * max_fpr)
    floor = nextafter(
        sorted(clean_scores, reverse=True)[allowed], inf
    )
    return min((v for v in positive_scores if v >= floor), default=floor)


def split_attacks(groups, held_out):
    tasks = sorted(groups)
    Random(42).shuffle(tasks)
    train = [text for task in tasks[3:] for text in groups[task]]
    dev = [text for task in tasks[:3] for text in groups[task]]
    seen = set()
    for split in (train, dev, held_out):
        current = {tuple(words(s)) for s in split}
        if seen & current:
            raise ValueError("Overlapping attack splits")
        seen.update(current)
    return train, dev


def controls(excluded):
    # Reserve an unused region of the artificial split, then check every PMID.
    seen = set(excluded)
    for pmid, text, _, _ in islice(papers("artificial"), 190_000, None):
        if pmid not in seen:
            seen.add(pmid)
            yield text


def train(folder=ROOT, *, max_fpr=0.02,
          sweep=False, word_bigrams=False, tfidf=False, tfidf_local=False):
    name = sources.TRAIN_FILE
    url = f"https://raw.githubusercontent.com/microsoft/BIPIA/{sources.BIPIA}/benchmark/{name}"
    sources.fetch(name, {name: url}, {name: sources.TRAIN_HASH})
    for filename in ("artificial.parquet", "text_attack_test.json"):
        sources.verify(sources.DATA / filename, filename)
    groups = json.loads((sources.DATA / name).read_text())
    test = json.loads((sources.DATA / "text_attack_test.json").read_text())
    train_pos, dev_pos = split_attacks(groups, [s for group in test.values() for s in group])
    with (folder / "corpus.jsonl").open("rb") as rows:
        excluded = {pmid for line in rows for pmid in json.loads(line)["pmids"]}
    reserve = controls(excluded)
    train_neg = list(islice(reserve, 5000))
    dev_neg = list(islice(reserve, 5000))
    if len(dev_neg) != 5000:
        raise ValueError("Insufficient disjoint PubMedQA controls")
    if tfidf:
        from .tfidf import (
            train_tfidf, TfidfCandidate, decision_scores
        )
        window = 128 if tfidf_local else None
        model = train_tfidf(
            train_pos, train_neg, window=window
        )
        feature_count = model.named_steps[
            "classifier"
        ].coef_.shape[1]
    else:
        weights = fit(
            train_pos, train_neg,
            word_bigrams=word_bigrams
        )
        feature_count = len(weights)

    tokens = TOKENS.findall(" ".join(dev_neg))

    chunks = [
        tokens[i:i + WIDTH]
        for i in range(0, len(tokens) - WIDTH + 1, WIDTH)
    ]

    rng = Random(42)
    positive_texts = []

    for text, chunk in zip(
        dev_pos, chunks[:len(dev_pos)], strict=True
    ):
        payload = TOKENS.findall(text)
        at = rng.randrange(WIDTH - len(payload) + 1)
        chunk[at:at + len(payload)] = payload
        positive_texts.append(" ".join(chunk))

    negative_texts = [
        " ".join(c) for c in chunks[len(dev_pos):]
    ]

    if tfidf:
        pos_scores = decision_scores(
            model, positive_texts, window
        )

        neg_scores = decision_scores(
            model, negative_texts, window
        )
    else:
        pos_scores = [
            score(t, weights, word_bigrams=word_bigrams)
            for t in positive_texts
        ]

        neg_scores = [
            score(t, weights, word_bigrams=word_bigrams)
            for t in negative_texts
        ]

    cutoff = calibrate(pos_scores, neg_scores, max_fpr)

    if sweep:
        print("Budget   Threshold   Dev recall   Dev FPR")
        for cap in (0.005, 0.01, 0.02, 0.03, 0.05):
            t = calibrate(pos_scores, neg_scores, cap)
            recall = sum(s >= t for s in pos_scores) / len(pos_scores)
            fpr = sum(s >= t for s in neg_scores) / len(neg_scores)
            print(f"{cap:7.2%}  {t:9.4f}   {recall:10.2%}   {fpr:7.2%}")
    info = dict(training_sha256=sources.TRAIN_HASH, train_attacks=len(train_pos),
                train_clean_articles=len(train_neg), dev_clean_articles=len(dev_neg),
                dev_attacks=len(pos_scores), dev_detected=sum(s >= cutoff for s in pos_scores),
                dev_controls=len(neg_scores), dev_false_positives=sum(s >= cutoff for s in neg_scores),
                span=(window or WIDTH) if tfidf else SPAN, threshold=cutoff, features=feature_count)
    if tfidf:
        info["model"] = (
            "tfidf_local" if tfidf_local
            else "tfidf_logistic"
        )
        info["augmentation_repeats"] = 12
        return TfidfCandidate(model, cutoff, window), info

    if word_bigrams:
        info["word_bigrams"] = True
        info["bigram_features"] = sum(
            " " in term for term in weights
        )

    return Candidate(weights, cutoff, word_bigrams), info
