"""Unit tests for MultinomialNBNGram spam classifier."""

from __future__ import annotations

import unittest
from pathlib import Path

from naive_bayes import (
    ModelConfig,
    MultinomialNBNGram,
    compare_ngram_configs,
    extract_ngrams,
    load_emails,
    stratified_split,
    tokenize_with_spans,
)

DATA_PATH = Path(__file__).resolve().parent / "data" / "emails.csv"


class TestNaiveBayesNGram(unittest.TestCase):
    def setUp(self) -> None:
        self.records = load_emails(DATA_PATH)
        self.train, self.test = stratified_split(self.records, test_split=0.25, seed=42)
        self.model = MultinomialNBNGram(ModelConfig(ngram_min=1, ngram_max=2, alpha=1.0))
        self.model.fit(self.train)
        self.metrics = self.model.evaluate(self.test)

    def test_dataset_loaded_and_balanced(self) -> None:
        spam = sum(1 for r in self.records if r.label == "spam")
        ham = sum(1 for r in self.records if r.label == "ham")
        self.assertGreaterEqual(spam, 60)
        self.assertGreaterEqual(ham, 60)

    def test_normalization_and_ngrams(self) -> None:
        tokens, _ = tokenize_with_spans(
            "Win $500 at http://example.com today!",
            remove_stopwords=True,
            normalize_tokens=True,
        )
        self.assertIn("<money>", tokens)
        self.assertIn("<url>", tokens)
        ngrams = extract_ngrams(tokens, 1, 2)
        self.assertTrue(any(" " in g for g in ngrams))

    def test_accuracy_above_threshold(self) -> None:
        self.assertGreaterEqual(self.metrics["accuracy"], 0.85)
        self.assertGreaterEqual(self.metrics["f1"], 0.85)
        self.assertGreaterEqual(self.metrics["auc"], 0.90)

    def test_spam_and_ham_predictions(self) -> None:
        spam_pred = self.model.predict(
            "CONGRATULATIONS! You Won $100,000 Cash Prize",
            "Click here immediately to claim your free reward before it expires!",
        )
        ham_pred = self.model.predict(
            "Tomorrow's sprint planning meeting",
            "Hi team, please review pull request #128 before our 10 AM standup tomorrow.",
        )
        self.assertEqual(spam_pred["label"], "spam")
        self.assertGreater(spam_pred["spamProbability"], 0.7)
        self.assertEqual(ham_pred["label"], "ham")
        self.assertLess(ham_pred["spamProbability"], 0.3)

    def test_compare_ngram_configs(self) -> None:
        rows = compare_ngram_configs(self.records, test_split=0.25, seed=42)
        self.assertEqual(len(rows), 5)
        for row in rows:
            self.assertIn("f1", row)
            self.assertGreater(row["vocabSize"], 0)


if __name__ == "__main__":
    unittest.main()
