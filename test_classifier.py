"""Автоматизирани unit тестове за класификатора на новини/статии."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from news_classifier import (
    CATEGORIES,
    HybridNewsClassifier,
    KeywordClassifier,
    MultinomialNaiveBayes,
    cross_validate,
    evaluate_classifier,
    get_default_dataset,
    load_dataset,
    preprocess_text,
    tokenize,
    train_test_split,
)


class TestPreprocessing(unittest.TestCase):
    def test_tokenize_handles_cyrillic_and_latin(self) -> None:
        tokens = tokenize("Нов 5G смартфон и Python 3.14!")
        self.assertEqual(tokens, ["нов", "5g", "смартфон", "и", "python", "3", "14"])

    def test_preprocess_removes_stopwords_and_digits(self) -> None:
        feats = preprocess_text("Това е мач с 2 гола на стадиона.", ngram_range=(1, 1))
        self.assertNotIn("това", feats)
        self.assertNotIn("е", feats)
        self.assertNotIn("2", feats)
        self.assertTrue(any(f.startswith("стадион") for f in feats))

    def test_bigrams_generated(self) -> None:
        feats = preprocess_text("изкуствен интелект процесор", ngram_range=(1, 2))
        self.assertTrue(any(" " in f for f in feats))


class TestKeywordClassifier(unittest.TestCase):
    def setUp(self) -> None:
        self.clf = KeywordClassifier()

    def test_predicts_each_category(self) -> None:
        self.assertEqual(
            self.clf.predict("Отборът спечели футболния мач след дузпа на стадиона."),
            "спорт",
        )
        self.assertEqual(
            self.clf.predict("Нов алгоритъм с изкуствен интелект и облачни сървъри."),
            "технологии",
        )
        self.assertEqual(
            self.clf.predict("Премиера на пиеса в театъра и изложба в галерията."),
            "култура",
        )

    def test_empty_text_returns_uniform_probabilities(self) -> None:
        probs = self.clf.predict_proba("Някакво обикновено изречение без специални термини.")
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        for p in probs.values():
            self.assertAlmostEqual(p, 1.0 / 3.0, places=6)

    def test_short_keyword_does_not_false_match_prefix(self) -> None:
        # "голям" не трябва да съвпада с късата ключова дума "гол"
        matches = self.clf.match_keywords("Голям успех за изкуството.")
        sport_tokens = [m.matched_token for m in matches["спорт"]]
        self.assertNotIn("голям", sport_tokens)

    def test_tech_terms_do_not_false_match_culture(self) -> None:
        # "изкуствен", "операционна", "графични" не трябва да активират "култура"
        matches = self.clf.match_keywords(
            "Нов изкуствен интелект, операционна система и графични процесори."
        )
        self.assertEqual(matches["култура"], [])
        self.assertGreater(len(matches["технологии"]), 0)


class TestMultinomialNaiveBayes(unittest.TestCase):
    def setUp(self) -> None:
        self.texts, self.labels = get_default_dataset()
        self.clf = MultinomialNaiveBayes(alpha=1.0, ngram_range=(1, 2))
        self.clf.fit(self.texts, self.labels)

    def test_probabilities_sum_to_one(self) -> None:
        for text in [
            "Футболен мач и гол в Шампионската лига.",
            "Квантов компютър и киберсигурност.",
            "Симфоничен концерт на оркестъра в зала.",
            "",
            "непознатадума123456",
        ]:
            probs = self.clf.predict_proba(text)
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
            self.assertTrue(all(0.0 <= p <= 1.0 for p in probs.values()))

    def test_predicts_unseen_examples(self) -> None:
        self.assertEqual(
            self.clf.predict("Тенисистът спечели турнира след два сета на финала."),
            "спорт",
        )
        self.assertEqual(
            self.clf.predict("Смартфонът има бърз процесор, криптиране и софтуерни актуализации."),
            "технологии",
        )
        self.assertEqual(
            self.clf.predict("Филхармонията и хорът изнесоха концерт, а галерията откри изложба."),
            "култура",
        )

    def test_save_and_load_preserves_predictions(self) -> None:
        sample = "Нов софтуер с изкуствен интелект за анализ на данни."
        before = self.clf.predict_proba(sample)
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "nb_model.json"
            self.clf.save(model_path)
            loaded = MultinomialNaiveBayes.load(model_path)
        after = loaded.predict_proba(sample)
        for c in CATEGORIES:
            self.assertAlmostEqual(before[c], after[c], places=8)

    def test_unfitted_raises_error(self) -> None:
        fresh = MultinomialNaiveBayes()
        with self.assertRaises(RuntimeError):
            fresh.predict("тест")


class TestHybridAndEvaluation(unittest.TestCase):
    def test_hybrid_cross_validation_high_accuracy(self) -> None:
        texts, labels = get_default_dataset()
        cv_nb = cross_validate(
            lambda: MultinomialNaiveBayes(alpha=1.0, ngram_range=(1, 2)),
            texts,
            labels,
            k=5,
            seed=42,
        )
        cv_hyb = cross_validate(
            lambda: HybridNewsClassifier(keyword_weight=0.35, nb_alpha=1.0),
            texts,
            labels,
            k=5,
            seed=42,
        )
        self.assertGreaterEqual(cv_nb["mean_accuracy"], 0.85)
        self.assertGreaterEqual(cv_hyb["mean_accuracy"], 0.90)

    def test_train_test_split_stratified(self) -> None:
        texts, labels = get_default_dataset()
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, seed=42, stratify=True
        )
        self.assertEqual(len(X_train) + len(X_test), len(texts))
        for cat in CATEGORIES:
            self.assertEqual(y_test.count(cat), 6)

        clf = HybridNewsClassifier().fit(X_train, y_train)
        res = evaluate_classifier(clf, X_test, y_test)
        self.assertGreaterEqual(res.accuracy, 0.85)

    def test_load_custom_json_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "data.json"
            json_path.write_text(
                json.dumps(
                    [
                        {"text": "Мач по футбол", "label": "спорт"},
                        {"text": "Нов процесор", "label": "технологии"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            t_j, l_j = load_dataset(json_path)
            self.assertEqual(l_j, ["спорт", "технологии"])
            self.assertEqual(len(t_j), 2)

            csv_path = Path(tmpdir) / "data.csv"
            csv_path.write_text(
                "text,label\nИзложба в галерията,култура\n",
                encoding="utf-8",
            )
            t_c, l_c = load_dataset(csv_path)
            self.assertEqual(t_c, ["Изложба в галерията"])
            self.assertEqual(l_c, ["култура"])


class TestWebClassifierService(unittest.TestCase):
    def setUp(self) -> None:
        from web_server import ClassifierService

        texts, labels = get_default_dataset()
        self.service = ClassifierService(texts, labels)

    def test_classify_returns_full_breakdown(self) -> None:
        result = self.service.classify(
            "Нов процесор с изкуствен интелект и облачни сървъри.",
            alpha=0.8,
            keyword_weight=0.4,
        )
        self.assertEqual(result["hybrid"]["prediction"], "технологии")
        self.assertAlmostEqual(sum(result["hybrid"]["probabilities"].values()), 1.0, places=6)
        self.assertGreater(len(result["keyword"]["highlights"]), 0)
        self.assertGreater(len(result["naive_bayes"]["top_contributors"]), 0)

    def test_metrics_and_add_article_retrains(self) -> None:
        metrics = self.service.get_metrics()
        self.assertIn("hybrid", metrics["models"])
        self.assertIn("naive_bayes", metrics["models"])
        self.assertIn("keyword", metrics["models"])
        initial_total = metrics["dataset"]["total"]

        added = self.service.add_article(
            "Нова театрална пиеса и класически концерт в центъра на града.",
            "култура",
        )
        self.assertEqual(added["total"], initial_total + 1)
        self.assertEqual(self.service.get_dataset_payload()["total"], initial_total + 1)


if __name__ == "__main__":
    unittest.main()
