"""Хибриден класификатор, комбиниращ ключови думи и Multinomial Naive Bayes."""

from __future__ import annotations

from typing import Iterable

from .keyword_classifier import KeywordClassifier
from .naive_bayes import MultinomialNaiveBayes


class HybridNewsClassifier:
    """Ансамбъл от KeywordClassifier и MultinomialNaiveBayes.

    Комбинира вероятностите от двата метода с тегла (keyword_weight + nb_weight = 1).
    Ако текстът няма нито една намерена ключова дума, разчита изцяло на Naive Bayes.
    """

    def __init__(
        self,
        keyword_weight: float = 0.35,
        nb_alpha: float = 1.0,
        ngram_range: tuple[int, int] = (1, 2),
        keyword_classifier: KeywordClassifier | None = None,
        nb_classifier: MultinomialNaiveBayes | None = None,
    ) -> None:
        if not 0.0 <= keyword_weight <= 1.0:
            raise ValueError("keyword_weight трябва да бъде между 0.0 и 1.0.")
        self.keyword_weight = keyword_weight
        self.nb_weight = 1.0 - keyword_weight
        self.keyword_classifier = keyword_classifier or KeywordClassifier()
        self.nb_classifier = nb_classifier or MultinomialNaiveBayes(
            alpha=nb_alpha,
            ngram_range=ngram_range,
        )
        self.classes_: list[str] = []

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> "HybridNewsClassifier":
        """Обучава Multinomial Naive Bayes и синхронизира класовете."""
        text_list = list(texts)
        label_list = list(labels)
        self.keyword_classifier.fit(text_list, label_list)
        self.nb_classifier.fit(text_list, label_list)
        self.classes_ = sorted(
            set(self.keyword_classifier.classes_) | set(self.nb_classifier.classes_)
        )
        return self

    def predict_proba(self, text: str) -> dict[str, float]:
        """Изчислява комбинираните вероятности за всяка категория."""
        kw_scores = self.keyword_classifier.score_text(text)
        nb_probs = self.nb_classifier.predict_proba(text)

        # Ако няма нито една съвпаднала ключова дума, доверяваме се на Naive Bayes
        if sum(kw_scores.values()) == 0.0:
            return {c: nb_probs.get(c, 0.0) for c in self.classes_}

        kw_probs = self.keyword_classifier.predict_proba(text)
        combined = {
            c: self.keyword_weight * kw_probs.get(c, 0.0)
            + self.nb_weight * nb_probs.get(c, 0.0)
            for c in self.classes_
        }
        total = sum(combined.values())
        if total == 0.0:
            uniform = 1.0 / len(self.classes_)
            return {c: uniform for c in self.classes_}
        return {c: combined[c] / total for c in self.classes_}

    def predict(self, text: str) -> str:
        """Предсказва крайната категория за единичен текст."""
        probs = self.predict_proba(text)
        return max(self.classes_, key=lambda c: (probs[c], c))

    def predict_batch(self, texts: Iterable[str]) -> list[str]:
        """Предсказва категории за списък от текстове."""
        return [self.predict(t) for t in texts]

    def explain(self, text: str) -> dict[str, object]:
        """Връща комбинирано обяснение от двата класификатора."""
        kw_info = self.keyword_classifier.explain(text)
        nb_info = self.nb_classifier.explain(text)
        combined_probs = self.predict_proba(text)
        predicted = max(self.classes_, key=lambda c: (combined_probs[c], c))
        return {
            "prediction": predicted,
            "probabilities": combined_probs,
            "keyword_details": kw_info,
            "naive_bayes_details": nb_info,
        }

