"""Multinomial Naive Bayes + N-Gram Spam Classifier built from scratch.

Supports:
- Configurable n-gram ranges: (1, 1), (1, 2), (1, 3), (2, 2), (3, 3), etc.
- Laplace / Lidstone smoothing (alpha)
- Optional stopword removal
- Optional token normalization (<url>, <email>, <money>, <num>, <exclaim>)
- Minimum document frequency pruning
- Stratified train/test evaluation with accuracy, precision, recall, F1,
  confusion matrix, ROC curve, and AUC
- Per-n-gram log-odds explainability for any prediction
- Side-by-side comparison across n-gram configurations
"""

from __future__ import annotations

import csv
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his",
    "i", "if", "in", "into", "is", "it", "its", "just", "me", "my", "no",
    "not", "of", "on", "or", "our", "ours", "she", "so", "than", "that",
    "the", "their", "theirs", "them", "then", "there", "these", "they",
    "this", "those", "to", "too", "up", "us", "very", "was", "we", "were",
    "what", "when", "where", "which", "who", "will", "with", "would", "you",
    "your", "yours", "about", "after", "all", "also", "am", "any", "because",
    "before", "between", "both", "but", "can", "could", "did", "do", "does",
    "doing", "down", "during", "each", "few", "more", "most", "other", "out",
    "over", "own", "same", "should", "some", "such", "under", "until", "while",
}

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
MONEY_RE = re.compile(r"(?:\$|€|£|₹)\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:usd|eur|gbp|btc)\b", re.IGNORECASE)
PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?%")
NUMBER_RE = re.compile(r"\b\d[\d,./:-]*\b")
TOKEN_RE = re.compile(r"<[a-z]+>|[a-z]+(?:'[a-z]+)?")


@dataclass
class EmailRecord:
    id: int
    label: str  # "spam" or "ham"
    subject: str
    body: str

    @property
    def text(self) -> str:
        return f"{self.subject} {self.body}".strip()


@dataclass
class ModelConfig:
    ngram_min: int = 1
    ngram_max: int = 2
    alpha: float = 1.0
    remove_stopwords: bool = True
    normalize_tokens: bool = True
    min_df: int = 1
    test_split: float = 0.25
    seed: int = 42

    def to_dict(self) -> dict:
        return {
            "ngramMin": self.ngram_min,
            "ngramMax": self.ngram_max,
            "alpha": round(self.alpha, 4),
            "removeStopwords": self.remove_stopwords,
            "normalizeTokens": self.normalize_tokens,
            "minDf": self.min_df,
            "testSplit": round(self.test_split, 2),
            "seed": self.seed,
        }


def tokenize_with_spans(
    text: str,
    *,
    remove_stopwords: bool = True,
    normalize_tokens: bool = True,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Return normalized tokens and (token, original_substring) pairs for display."""
    cleaned = text
    if normalize_tokens:
        cleaned = URL_RE.sub(" <url> ", cleaned)
        cleaned = EMAIL_RE.sub(" <email> ", cleaned)
        cleaned = MONEY_RE.sub(" <money> ", cleaned)
        cleaned = PERCENT_RE.sub(" <percent> ", cleaned)
        cleaned = NUMBER_RE.sub(" <num> ", cleaned)

    tokens: List[str] = []
    display_pairs: List[Tuple[str, str]] = []
    for match in TOKEN_RE.finditer(cleaned.lower()):
        tok = match.group(0)
        if tok.startswith("<") and tok.endswith(">"):
            tokens.append(tok)
            display_pairs.append((tok, tok))
            continue
        if len(tok) < 2:
            continue
        if remove_stopwords and tok in STOPWORDS:
            continue
        tokens.append(tok)
        display_pairs.append((tok, tok))
    return tokens, display_pairs


def extract_ngrams(
    tokens: Sequence[str],
    ngram_min: int,
    ngram_max: int,
) -> List[str]:
    """Extract contiguous n-grams for n in [ngram_min, ngram_max]."""
    ngrams: List[str] = []
    length = len(tokens)
    for n in range(max(1, ngram_min), max(ngram_min, ngram_max) + 1):
        if length < n:
            continue
        for i in range(length - n + 1):
            ngrams.append(" ".join(tokens[i : i + n]))
    return ngrams


def load_emails(csv_path: Path) -> List[EmailRecord]:
    records: List[EmailRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            label = (row.get("label") or "").strip().lower()
            if label not in ("spam", "ham"):
                continue
            subject = (row.get("subject") or "").strip()
            body = (row.get("body") or "").strip()
            if not subject and not body:
                continue
            records.append(EmailRecord(id=idx, label=label, subject=subject, body=body))
    return records


def save_email(csv_path: Path, label: str, subject: str, body: str) -> EmailRecord:
    records = load_emails(csv_path)
    next_id = (max((r.id for r in records), default=0)) + 1
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([label, subject, body])
    return EmailRecord(id=next_id, label=label, subject=subject, body=body)


def stratified_split(
    records: Sequence[EmailRecord],
    test_split: float = 0.25,
    seed: int = 42,
) -> Tuple[List[EmailRecord], List[EmailRecord]]:
    rng = random.Random(seed)
    spam = [r for r in records if r.label == "spam"]
    ham = [r for r in records if r.label == "ham"]
    rng.shuffle(spam)
    rng.shuffle(ham)

    n_spam_test = max(1, min(len(spam) - 1, round(len(spam) * test_split)))
    n_ham_test = max(1, min(len(ham) - 1, round(len(ham) * test_split)))

    test = spam[:n_spam_test] + ham[:n_ham_test]
    train = spam[n_spam_test:] + ham[n_ham_test:]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class MultinomialNBNGram:
    """Multinomial Naive Bayes text classifier with n-gram feature extraction."""

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        self.config = config or ModelConfig()
        self.vocab: set[str] = set()
        self.doc_counts: Dict[str, int] = {"spam": 0, "ham": 0}
        self.ngram_counts: Dict[str, Counter[str]] = {"spam": Counter(), "ham": Counter()}
        self.total_ngrams: Dict[str, int] = {"spam": 0, "ham": 0}
        self.log_prior: Dict[str, float] = {"spam": math.log(0.5), "ham": math.log(0.5)}
        self.doc_freq: Counter[str] = Counter()
        self.train_records: List[EmailRecord] = []
        self.test_records: List[EmailRecord] = []
        self.metrics: dict = {}
        self.trained_at: float = 0.0
        self.train_ms: float = 0.0

    def _featurize(self, text: str) -> Tuple[List[str], List[str]]:
        tokens, _ = tokenize_with_spans(
            text,
            remove_stopwords=self.config.remove_stopwords,
            normalize_tokens=self.config.normalize_tokens,
        )
        ngrams = extract_ngrams(tokens, self.config.ngram_min, self.config.ngram_max)
        return tokens, ngrams

    def fit(self, records: Sequence[EmailRecord]) -> None:
        t0 = time.perf_counter()
        self.train_records = list(records)
        self.doc_counts = {"spam": 0, "ham": 0}
        raw_counts: Dict[str, Counter[str]] = {"spam": Counter(), "ham": Counter()}
        doc_freq: Counter[str] = Counter()

        for rec in records:
            self.doc_counts[rec.label] += 1
            _, ngrams = self._featurize(rec.text)
            for ng in ngrams:
                raw_counts[rec.label][ng] += 1
            for ng in set(ngrams):
                doc_freq[ng] += 1

        self.doc_freq = doc_freq
        self.vocab = {ng for ng, df in doc_freq.items() if df >= self.config.min_df}
        if not self.vocab:
            self.vocab = set(doc_freq.keys())

        self.ngram_counts = {"spam": Counter(), "ham": Counter()}
        for cls in ("spam", "ham"):
            for ng, cnt in raw_counts[cls].items():
                if ng in self.vocab:
                    self.ngram_counts[cls][ng] = cnt
            self.total_ngrams[cls] = sum(self.ngram_counts[cls].values())

        total_docs = max(1, self.doc_counts["spam"] + self.doc_counts["ham"])
        self.log_prior["spam"] = math.log((self.doc_counts["spam"] + 1e-9) / total_docs)
        self.log_prior["ham"] = math.log((self.doc_counts["ham"] + 1e-9) / total_docs)
        self.train_ms = (time.perf_counter() - t0) * 1000.0
        self.trained_at = time.time()

    def _log_likelihood(self, ngram: str, cls: str) -> float:
        alpha = max(0.01, self.config.alpha)
        vocab_size = max(1, len(self.vocab))
        count = self.ngram_counts[cls].get(ngram, 0)
        return math.log((count + alpha) / (self.total_ngrams[cls] + alpha * vocab_size))

    def predict(self, subject: str, body: str) -> dict:
        t0 = time.perf_counter()
        full_text = f"{subject} {body}".strip()
        tokens, ngrams = self._featurize(full_text)
        counts = Counter(ngrams)

        spam_ll_sum = 0.0
        ham_ll_sum = 0.0
        matched_ngrams = 0
        contributions: List[dict] = []

        for ng, freq in counts.items():
            in_vocab = ng in self.vocab
            if not in_vocab:
                continue
            matched_ngrams += 1
            ll_spam = self._log_likelihood(ng, "spam")
            ll_ham = self._log_likelihood(ng, "ham")
            spam_ll_sum += freq * ll_spam
            ham_ll_sum += freq * ll_ham
            log_odds = ll_spam - ll_ham
            total_impact = freq * log_odds
            contributions.append({
                "ngram": ng,
                "order": len(ng.split()),
                "count": freq,
                "spamCount": self.ngram_counts["spam"].get(ng, 0),
                "hamCount": self.ngram_counts["ham"].get(ng, 0),
                "logOdds": round(log_odds, 4),
                "impact": round(total_impact, 4),
                "direction": "spam" if total_impact > 0 else "ham",
            })

        log_score_spam = self.log_prior["spam"] + spam_ll_sum
        log_score_ham = self.log_prior["ham"] + ham_ll_sum
        log_odds_total = log_score_spam - log_score_ham
        prob_spam = _sigmoid(log_odds_total)
        prob_ham = 1.0 - prob_spam
        label = "spam" if prob_spam >= 0.5 else "ham"
        confidence = max(prob_spam, prob_ham)

        contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
        top_spam = [c for c in contributions if c["impact"] > 0][:8]
        top_ham = [c for c in contributions if c["impact"] < 0][:8]

        # Build word-level highlight scores using all matching n-grams containing each token
        token_scores: Dict[str, float] = {}
        for c in contributions:
            parts = c["ngram"].split()
            share = c["logOdds"] / max(1, len(parts))
            for p in parts:
                token_scores[p] = token_scores.get(p, 0.0) + share

        highlights = self._build_highlights(full_text, token_scores)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "label": label,
            "spamProbability": round(prob_spam, 6),
            "hamProbability": round(prob_ham, 6),
            "confidence": round(confidence, 6),
            "logOdds": round(log_odds_total, 4),
            "bayesBreakdown": {
                "logPriorSpam": round(self.log_prior["spam"], 4),
                "logPriorHam": round(self.log_prior["ham"], 4),
                "logLikelihoodSpam": round(spam_ll_sum, 4),
                "logLikelihoodHam": round(ham_ll_sum, 4),
                "posteriorScoreSpam": round(log_score_spam, 4),
                "posteriorScoreHam": round(log_score_ham, 4),
            },
            "stats": {
                "tokenCount": len(tokens),
                "ngramCount": len(ngrams),
                "uniqueNgrams": len(counts),
                "matchedVocabNgrams": matched_ngrams,
                "vocabCoverage": round(matched_ngrams / max(1, len(counts)), 4),
                "latencyMs": round(latency_ms, 3),
            },
            "topSpamSignals": top_spam,
            "topHamSignals": top_ham,
            "contributions": contributions[:20],
            "highlights": highlights,
        }

    def _build_highlights(self, text: str, token_scores: Dict[str, float]) -> List[dict]:
        """Split original text into chunks annotated with spam/ham token scores."""
        spans: List[dict] = []
        pattern = re.compile(
            r"(https?://\S+|www\.\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b|(?:\$|€|£|₹)\s?\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?%|\b\d[\d,./:-]*\b|[A-Za-z]+(?:'[A-Za-z]+)?|[^A-Za-z0-9]+)"
        )
        for m in pattern.finditer(text):
            raw = m.group(0)
            lower = raw.lower()
            key: Optional[str] = None
            if self.config.normalize_tokens:
                if URL_RE.fullmatch(raw):
                    key = "<url>"
                elif EMAIL_RE.fullmatch(raw):
                    key = "<email>"
                elif MONEY_RE.fullmatch(raw):
                    key = "<money>"
                elif PERCENT_RE.fullmatch(raw):
                    key = "<percent>"
                elif NUMBER_RE.fullmatch(raw):
                    key = "<num>"
            if key is None and re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", raw):
                key = lower
            score = token_scores.get(key, 0.0) if key else 0.0
            spans.append({
                "text": raw,
                "token": key,
                "score": round(score, 4),
            })
        return spans

    def evaluate(self, test_records: Sequence[EmailRecord]) -> dict:
        self.test_records = list(test_records)
        tp = fp = tn = fn = 0
        scored: List[Tuple[float, int]] = []
        errors: List[dict] = []

        for rec in test_records:
            res = self.predict(rec.subject, rec.body)
            actual = 1 if rec.label == "spam" else 0
            pred = 1 if res["label"] == "spam" else 0
            prob_spam = res["spamProbability"]
            scored.append((prob_spam, actual))

            if actual == 1 and pred == 1:
                tp += 1
            elif actual == 0 and pred == 1:
                fp += 1
                errors.append({
                    "id": rec.id,
                    "actual": rec.label,
                    "predicted": res["label"],
                    "spamProbability": round(prob_spam, 4),
                    "subject": rec.subject,
                })
            elif actual == 0 and pred == 0:
                tn += 1
            else:
                fn += 1
                errors.append({
                    "id": rec.id,
                    "actual": rec.label,
                    "predicted": res["label"],
                    "spamProbability": round(prob_spam, 4),
                    "subject": rec.subject,
                })

        total = max(1, tp + fp + tn + fn)
        accuracy = (tp + tn) / total
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2 * precision * recall) / max(1e-9, precision + recall)
        specificity = tn / max(1, tn + fp)

        roc_points, auc = _compute_roc_auc(scored)

        ngram_order_counts: Dict[str, int] = defaultdict(int)
        for ng in self.vocab:
            ngram_order_counts[str(len(ng.split()))] += 1

        self.metrics = {
            "config": self.config.to_dict(),
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "specificity": round(specificity, 4),
            "auc": round(auc, 4),
            "confusionMatrix": {
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "total": total,
            },
            "rocCurve": roc_points,
            "vocabulary": {
                "size": len(self.vocab),
                "spamTokens": self.total_ngrams["spam"],
                "hamTokens": self.total_ngrams["ham"],
                "byOrder": dict(sorted(ngram_order_counts.items())),
            },
            "datasetSplit": {
                "trainTotal": len(self.train_records),
                "trainSpam": self.doc_counts["spam"],
                "trainHam": self.doc_counts["ham"],
                "testTotal": len(test_records),
                "testSpam": sum(1 for r in test_records if r.label == "spam"),
                "testHam": sum(1 for r in test_records if r.label == "ham"),
            },
            "trainMs": round(self.train_ms, 2),
            "misclassified": errors[:12],
        }
        return self.metrics

    def top_ngrams(self, limit: int = 25, order: Optional[int] = None, query: str = "") -> dict:
        q = query.strip().lower()
        items: List[dict] = []
        for ng in self.vocab:
            ord_n = len(ng.split())
            if order is not None and ord_n != order:
                continue
            if q and q not in ng:
                continue
            sc = self.ngram_counts["spam"].get(ng, 0)
            hc = self.ngram_counts["ham"].get(ng, 0)
            ll_s = self._log_likelihood(ng, "spam")
            ll_h = self._log_likelihood(ng, "ham")
            log_odds = ll_s - ll_h
            items.append({
                "ngram": ng,
                "order": ord_n,
                "spamCount": sc,
                "hamCount": hc,
                "totalCount": sc + hc,
                "logOdds": round(log_odds, 4),
                "probSpamGivenToken": round(_sigmoid(log_odds), 4),
            })

        spam_top = sorted(items, key=lambda x: x["logOdds"], reverse=True)[:limit]
        ham_top = sorted(items, key=lambda x: x["logOdds"])[:limit]
        return {
            "spam": spam_top,
            "ham": ham_top,
            "totalMatched": len(items),
        }


def _compute_roc_auc(scored: Sequence[Tuple[float, int]]) -> Tuple[List[dict], float]:
    """Compute ROC curve points and trapezoidal AUC score."""
    if not scored:
        return [{"fpr": 0.0, "tpr": 0.0, "threshold": 1.0}, {"fpr": 1.0, "tpr": 1.0, "threshold": 0.0}], 0.5

    pos_total = max(1, sum(1 for _, y in scored if y == 1))
    neg_total = max(1, sum(1 for _, y in scored if y == 0))
    thresholds = sorted({round(p, 4) for p, _ in scored}, reverse=True)
    # Include endpoints
    curve: List[dict] = [{"fpr": 0.0, "tpr": 0.0, "threshold": 1.0}]
    for th in thresholds:
        tp = sum(1 for p, y in scored if p >= th and y == 1)
        fp = sum(1 for p, y in scored if p >= th and y == 0)
        curve.append({
            "fpr": round(fp / neg_total, 4),
            "tpr": round(tp / pos_total, 4),
            "threshold": th,
        })
    curve.append({"fpr": 1.0, "tpr": 1.0, "threshold": 0.0})

    # Deduplicate consecutive identical (fpr, tpr)
    compact = [curve[0]]
    for pt in curve[1:]:
        if pt["fpr"] != compact[-1]["fpr"] or pt["tpr"] != compact[-1]["tpr"]:
            compact.append(pt)

    auc = 0.0
    for i in range(1, len(compact)):
        x0, y0 = compact[i - 1]["fpr"], compact[i - 1]["tpr"]
        x1, y1 = compact[i]["fpr"], compact[i]["tpr"]
        auc += (x1 - x0) * (y0 + y1) / 2.0

    return compact, max(0.0, min(1.0, auc))


def compare_ngram_configs(
    records: Sequence[EmailRecord],
    *,
    alpha: float = 1.0,
    remove_stopwords: bool = True,
    normalize_tokens: bool = True,
    test_split: float = 0.25,
    seed: int = 42,
) -> List[dict]:
    """Benchmark multiple n-gram ranges on the exact same stratified split."""
    presets = [
        ("Unigrams (1–1)", 1, 1),
        ("Bigrams (2–2)", 2, 2),
        ("Trigrams (3–3)", 3, 3),
        ("Uni + Bi (1–2)", 1, 2),
        ("Uni + Bi + Tri (1–3)", 1, 3),
    ]
    train, test = stratified_split(records, test_split=test_split, seed=seed)
    results: List[dict] = []
    for name, n_min, n_max in presets:
        cfg = ModelConfig(
            ngram_min=n_min,
            ngram_max=n_max,
            alpha=alpha,
            remove_stopwords=remove_stopwords,
            normalize_tokens=normalize_tokens,
            min_df=1,
            test_split=test_split,
            seed=seed,
        )
        model = MultinomialNBNGram(cfg)
        model.fit(train)
        m = model.evaluate(test)
        results.append({
            "label": name,
            "ngramMin": n_min,
            "ngramMax": n_max,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "auc": m["auc"],
            "vocabSize": m["vocabulary"]["size"],
            "trainMs": m["trainMs"],
            "confusionMatrix": m["confusionMatrix"],
        })
    return results


def dataset_summary(records: Sequence[EmailRecord]) -> dict:
    spam = [r for r in records if r.label == "spam"]
    ham = [r for r in records if r.label == "ham"]
    avg_len = sum(len(r.text.split()) for r in records) / max(1, len(records))
    spam_avg = sum(len(r.text.split()) for r in spam) / max(1, len(spam))
    ham_avg = sum(len(r.text.split()) for r in ham) / max(1, len(ham))
    return {
        "total": len(records),
        "spamCount": len(spam),
        "hamCount": len(ham),
        "spamRatio": round(len(spam) / max(1, len(records)), 4),
        "avgWords": round(avg_len, 1),
        "spamAvgWords": round(spam_avg, 1),
        "hamAvgWords": round(ham_avg, 1),
    }


def serialize_records(
    records: Sequence[EmailRecord],
    train_ids: set[int],
) -> List[dict]:
    return [
        {
            "id": r.id,
            "label": r.label,
            "subject": r.subject,
            "body": r.body,
            "split": "train" if r.id in train_ids else "test",
            "wordCount": len(r.text.split()),
        }
        for r in records
    ]


SAMPLE_EMAILS = [
    {
        "id": "s1",
        "title": "Prize Lottery Scam",
        "category": "spam",
        "subject": "CONGRATULATIONS! Claim Your $250,000 Cash Reward",
        "body": "You have been selected as our lucky sweepstakes winner! Click here immediately to verify your bank details and claim your free cash prize before it expires in 12 hours.",
    },
    {
        "id": "s2",
        "title": "Bank Phishing Alert",
        "category": "spam",
        "subject": "URGENT: Account Suspended — Verify Immediately",
        "body": "Suspicious login detected on your online banking account. Confirm your password and card PIN right now at http://secure-check-login.example to avoid permanent closure.",
    },
    {
        "id": "s3",
        "title": "Crypto 100x Pitch",
        "category": "spam",
        "subject": "Guaranteed 10x Bitcoin Profit This Week!",
        "body": "Limited VIP presale! Invest $200 today and earn guaranteed passive income with zero risk. Double your crypto instantly before spots close forever.",
    },
    {
        "id": "h1",
        "title": "Sprint Planning",
        "category": "ham",
        "subject": "Tomorrow's Sprint Planning & PR Review",
        "body": "Hi team, please review the backlog estimates and pull request #184 before our 10 AM standup tomorrow. Let me know if anything is blocked on staging.",
    },
    {
        "id": "h2",
        "title": "Order Receipt",
        "category": "ham",
        "subject": "Shipping Confirmation For Order #77421",
        "body": "Thank you for your order! Your package left our warehouse this afternoon and is scheduled to arrive on Thursday. Reply to support if you need help with your shipment.",
    },
    {
        "id": "h3",
        "title": "Coffee & Meetup",
        "category": "ham",
        "subject": "Re: Coffee Next Tuesday?",
        "body": "Hey Alex, great seeing you at the TypeScript meetup last night! Are you free around 11 AM on Tuesday to grab coffee near the office and chat about the migration?",
    },
]
