"""Реализация на Multinomial Naive Bayes от нулата с Лапласово изглаждане."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable

from .preprocessing import preprocess_text


class MultinomialNaiveBayes:
    """Класификатор Multinomial Naive Bayes за текстова класификация.

    Използва логаритмични вероятности за числена стабилност:
        log P(c | d) ∝ log P(c) + Σ_w count(w, d) * log P(w | c)

    където с Лапласово/Лидстоун изглаждане (alpha):
        P(w | c) = (count(w, c) + alpha) / (total_tokens_in_c + alpha * |V|)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        ngram_range: tuple[int, int] = (1, 2),
        use_stemming: bool = True,
        remove_stopwords: bool = True,
    ) -> None:
        if alpha <= 0:
            raise ValueError("Параметърът alpha трябва да бъде положително число.")
        self.alpha = alpha
        self.ngram_range = ngram_range
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords

        self.classes_: list[str] = []
        self.vocab_: set[str] = set()
        self.class_doc_counts_: dict[str, int] = {}
        self.class_log_prior_: dict[str, float] = {}
        self.feature_counts_: dict[str, Counter[str]] = {}
        self.class_total_tokens_: dict[str, int] = {}
        self._is_fitted: bool = False

    def _extract_features(self, text: str) -> list[str]:
        return preprocess_text(
            text,
            remove_stopwords=self.remove_stopwords,
            use_stemming=self.use_stemming,
            ngram_range=self.ngram_range,
        )

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> "MultinomialNaiveBayes":
        """Обучава Multinomial Naive Bayes върху предоставените текстове и етикети."""
        text_list = list(texts)
        label_list = list(labels)
        if not text_list or len(text_list) != len(label_list):
            raise ValueError("Обучаващите данни трябва да са непразни и с еднаква дължина.")

        self.classes_ = sorted(set(label_list))
        self.vocab_ = set()
        self.class_doc_counts_ = {c: 0 for c in self.classes_}
        self.feature_counts_ = {c: Counter() for c in self.classes_}
        self.class_total_tokens_ = {c: 0 for c in self.classes_}

        total_docs = len(text_list)
        for text, label in zip(text_list, label_list):
            self.class_doc_counts_[label] += 1
            features = self._extract_features(text)
            self.feature_counts_[label].update(features)
            self.class_total_tokens_[label] += len(features)
            self.vocab_.update(features)

        self.class_log_prior_ = {
            c: math.log(self.class_doc_counts_[c] / total_docs)
            for c in self.classes_
        }
        self._is_fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Моделът не е обучен. Извикайте fit() преди прогнозиране.")

    def _feature_log_prob(self, feature: str, category: str) -> float:
        vocab_size = max(1, len(self.vocab_))
        count = self.feature_counts_[category].get(feature, 0)
        denom = self.class_total_tokens_[category] + self.alpha * vocab_size
        return math.log((count + self.alpha) / denom)

    def predict_log_proba_raw(self, text: str) -> dict[str, float]:
        """Връща ненормализираните логаритмични оценки log P(c) + log P(d|c)."""
        self._check_fitted()
        features = self._extract_features(text)
        counts = Counter(features)
        scores: dict[str, float] = {}

        for category in self.classes_:
            score = self.class_log_prior_[category]
            for feat, cnt in counts.items():
                if feat in self.vocab_:
                    score += cnt * self._feature_log_prob(feat, category)
            scores[category] = score
        return scores

    def predict_proba(self, text: str) -> dict[str, float]:
        """Изчислява нормализираните апостериорни вероятности P(c | d)."""
        log_scores = self.predict_log_proba_raw(text)
        # Log-sum-exp трик за числена стабилност
        max_log = max(log_scores.values())
        exps = {c: math.exp(val - max_log) for c, val in log_scores.items()}
        total = sum(exps.values())
        return {c: exps[c] / total for c in self.classes_}

    def predict(self, text: str) -> str:
        """Предсказва най-вероятната категория за даден текст."""
        probs = self.predict_proba(text)
        return max(self.classes_, key=lambda c: (probs[c], c))

    def predict_batch(self, texts: Iterable[str]) -> list[str]:
        """Предсказва категории за поредица от текстове."""
        return [self.predict(t) for t in texts]

    def top_features(self, n: int = 10) -> dict[str, list[tuple[str, float]]]:
        """Връща най-информативните признаци за всяка категория.

        Оценката е log-odds отношение спрямо средната вероятност в останалите класове.
        """
        self._check_fitted()
        result: dict[str, list[tuple[str, float]]] = {}
        other_count = max(1, len(self.classes_) - 1)

        for cat in self.classes_:
            scored: list[tuple[str, float]] = []
            for feat in self.vocab_:
                if self.feature_counts_[cat].get(feat, 0) == 0:
                    continue
                p_cat = self._feature_log_prob(feat, cat)
                p_other = (
                    sum(
                        self._feature_log_prob(feat, other)
                        for other in self.classes_
                        if other != cat
                    )
                    / other_count
                )
                scored.append((feat, round(p_cat - p_other, 4)))
            scored.sort(key=lambda item: (-item[1], item[0]))
            result[cat] = scored[:n]
        return result

    def explain(self, text: str, top_k: int = 5) -> dict[str, object]:
        """Обяснява прогнозата, показвайки най-силно влияещите токени за класа."""
        self._check_fitted()
        probs = self.predict_proba(text)
        predicted = max(self.classes_, key=lambda c: (probs[c], c))
        features = self._extract_features(text)
        counts = Counter(f for f in features if f in self.vocab_)

        other_classes = [c for c in self.classes_ if c != predicted]
        contributions: list[tuple[str, float]] = []
        for feat, cnt in counts.items():
            p_pred = self._feature_log_prob(feat, predicted)
            p_rest = (
                sum(self._feature_log_prob(feat, oc) for oc in other_classes)
                / max(1, len(other_classes))
            )
            contributions.append((feat, round(cnt * (p_pred - p_rest), 4)))

        contributions.sort(key=lambda item: -item[1])
        return {
            "prediction": predicted,
            "probabilities": probs,
            "matched_vocab_features": len(counts),
            "top_contributors": contributions[:top_k],
        }

    def save(self, path: str | Path) -> None:
        """Записва обучения модел в JSON файл."""
        self._check_fitted()
        payload = {
            "alpha": self.alpha,
            "ngram_range": list(self.ngram_range),
            "use_stemming": self.use_stemming,
            "remove_stopwords": self.remove_stopwords,
            "classes": self.classes_,
            "vocab": sorted(self.vocab_),
            "class_doc_counts": self.class_doc_counts_,
            "class_log_prior": self.class_log_prior_,
            "feature_counts": {c: dict(cnt) for c, cnt in self.feature_counts_.items()},
            "class_total_tokens": self.class_total_tokens_,
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "MultinomialNaiveBayes":
        """Зарежда предварително записан модел от JSON файл."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            alpha=float(data["alpha"]),
            ngram_range=(int(data["ngram_range"][0]), int(data["ngram_range"][1])),
            use_stemming=bool(data["use_stemming"]),
            remove_stopwords=bool(data["remove_stopwords"]),
        )
        model.classes_ = list(data["classes"])
        model.vocab_ = set(data["vocab"])
        model.class_doc_counts_ = {k: int(v) for k, v in data["class_doc_counts"].items()}
        model.class_log_prior_ = {k: float(v) for k, v in data["class_log_prior"].items()}
        model.feature_counts_ = {
            k: Counter({fk: int(fv) for fk, fv in cnt.items()})
            for k, cnt in data["feature_counts"].items()
        }
        model.class_total_tokens_ = {
            k: int(v) for k, v in data["class_total_tokens"].items()
        }
        model._is_fitted = True
        return model

