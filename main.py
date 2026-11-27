"""CLI приложение за класификация на новини/статии (спорт, технологии, култура)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from news_classifier import (
    HybridNewsClassifier,
    KeywordClassifier,
    MultinomialNaiveBayes,
    cross_validate,
    evaluate_classifier,
    format_report,
    get_default_dataset,
    load_dataset,
    train_test_split,
)


def _configure_utf8_console() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if hasattr(sys.stdin, "reconfigure"):
        try:
            sys.stdin.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _format_probs(probs: dict[str, float]) -> str:
    ordered = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    return " | ".join(f"{cat}: {p:.1%}" for cat, p in ordered)


def print_prediction(
    text: str,
    kw_clf: KeywordClassifier,
    nb_clf: MultinomialNaiveBayes,
    hybrid_clf: HybridNewsClassifier,
) -> None:
    """Показва прогнозите и обясненията от трите класификатора за даден текст."""
    kw_info = kw_clf.explain(text)
    nb_info = nb_clf.explain(text, top_k=5)
    hyb_info = hybrid_clf.explain(text)

    print("\n" + "=" * 72)
    print(f"Текст: {text}")
    print("-" * 72)
    print(
        f"[Ключови думи]           -> {kw_info['prediction'].upper():<12} "
        f"({_format_probs(kw_info['probabilities'])})"
    )
    matched = kw_info["matched_keywords"]
    if matched:
        parts = [f"{cat}: {', '.join(words)}" for cat, words in matched.items()]
        print(f"  Намерени ключови думи: {'; '.join(parts)}")
    else:
        print("  Намерени ключови думи: няма съвпадения")

    print(
        f"[Multinomial Naive Bayes]-> {nb_info['prediction'].upper():<12} "
        f"({_format_probs(nb_info['probabilities'])})"
    )
    top_feats = nb_info["top_contributors"]
    if top_feats:
        formatted_feats = ", ".join(f"{f} ({w:+.2f})" for f, w in top_feats)
        print(f"  Най-влиятелни признаци: {formatted_feats}")

    print(
        f"[Хибриден модел]         -> {hyb_info['prediction'].upper():<12} "
        f"({_format_probs(hyb_info['probabilities'])})"
    )
    print("=" * 72)


def run_evaluation(
    texts: list[str],
    labels: list[str],
    alpha: float,
    keyword_weight: float,
    test_size: float,
    seed: int,
) -> tuple[KeywordClassifier, MultinomialNaiveBayes, HybridNewsClassifier]:
    """Извършва оценка на train/test разделяне и 5-кратна крос-валидация."""
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, seed=seed, stratify=True
    )

    kw_clf = KeywordClassifier().fit(X_train, y_train)
    nb_clf = MultinomialNaiveBayes(alpha=alpha, ngram_range=(1, 2)).fit(X_train, y_train)
    hybrid_clf = HybridNewsClassifier(
        keyword_weight=keyword_weight, nb_alpha=alpha, ngram_range=(1, 2)
    ).fit(X_train, y_train)

    print(
        f"Датасет: {len(texts)} статии "
        f"(обучение: {len(X_train)}, тест: {len(X_test)})\n"
    )

    for name, clf in [
        ("Класификатор по ключови думи", kw_clf),
        (f"Multinomial Naive Bayes (alpha={alpha})", nb_clf),
        (f"Хибриден класификатор (kw={keyword_weight:.2f}, nb={1 - keyword_weight:.2f})", hybrid_clf),
    ]:
        res = evaluate_classifier(clf, X_test, y_test)
        print(format_report(name, res))
        print()

    print("=== 5-кратна стратифицирана крос-валидация ===")
    cv_models = [
        ("Ключови думи", lambda: KeywordClassifier()),
        ("Multinomial Naive Bayes", lambda: MultinomialNaiveBayes(alpha=alpha, ngram_range=(1, 2))),
        (
            "Хибриден модел",
            lambda: HybridNewsClassifier(
                keyword_weight=keyword_weight, nb_alpha=alpha, ngram_range=(1, 2)
            ),
        ),
    ]
    print(f"{'Модел':<28} {'Средна точност':>16} {'Среден Macro F1':>17} {'Мин-Макс':>15}")
    print("-" * 78)
    for name, factory in cv_models:
        cv = cross_validate(factory, texts, labels, k=5, seed=seed)
        print(
            f"{name:<28} {cv['mean_accuracy']:>15.2%} {cv['mean_macro_f1']:>16.2%} "
            f"{cv['min_accuracy']:>6.0%}-{cv['max_accuracy']:<6.0%}"
        )

    # Преобучаване върху целия датасет за максимално качество при нови статии
    full_kw = KeywordClassifier().fit(texts, labels)
    full_nb = MultinomialNaiveBayes(alpha=alpha, ngram_range=(1, 2)).fit(texts, labels)
    full_hybrid = HybridNewsClassifier(
        keyword_weight=keyword_weight, nb_alpha=alpha, ngram_range=(1, 2)
    ).fit(texts, labels)

    print("\n=== Най-информативни признаци (Multinomial Naive Bayes) ===")
    for cat, feats in full_nb.top_features(n=8).items():
        feat_str = ", ".join(f"{w} ({score:+.2f})" for w, score in feats)
        print(f"  {cat:<12}: {feat_str}")

    return full_kw, full_nb, full_hybrid


def run_interactive(
    kw_clf: KeywordClassifier,
    nb_clf: MultinomialNaiveBayes,
    hybrid_clf: HybridNewsClassifier,
) -> None:
    """Интерактивен режим за класифициране на нови статии от конзолата."""
    print("\nИнтерактивен режим — въведете заглавие или текст на новина.")
    print("Напишете 'exit' или 'изход' за край.\n")
    while True:
        try:
            text = input("Новина> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nДовиждане!")
            break
        if not text:
            continue
        if text.lower() in {"exit", "quit", "изход", "край"}:
            print("Довиждане!")
            break
        print_prediction(text, kw_clf, nb_clf, hybrid_clf)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Класификатор на новини/статии (спорт, технологии, култура) "
        "по ключови думи и Multinomial Naive Bayes."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Път до CSV или JSON файл с колони/полета 'text' и 'label'.",
    )
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="Класифицира подадения текст и показва детайлно обяснение.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Стартира интерактивен режим за въвеждане на новини.",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Стартира уеб интерфейса с модерен дизайн в браузъра.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Хост адрес за уеб сървъра (по подразбиране: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Порт за уеб сървъра (по подразбиране: 8000).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Не отваря браузъра автоматично при --web.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Параметър за Лапласово изглаждане на Multinomial Naive Bayes (по подразбиране: 1.0).",
    )
    parser.add_argument(
        "--keyword-weight",
        type=float,
        default=0.35,
        help="Тегло на ключовите думи в хибридния модел [0..1] (по подразбиране: 0.35).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Дял на тестовата извадка при оценка (по подразбиране: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed за възпроизводимо разделяне на данните.",
    )
    parser.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="Записва обучения Multinomial Naive Bayes модел в JSON файл.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    args = build_parser().parse_args(argv)

    if args.web:
        from web_server import start_web_server

        return start_web_server(
            host=args.host,
            port=args.port,
            data_path=args.data,
            alpha=args.alpha,
            keyword_weight=args.keyword_weight,
            open_browser=not args.no_browser,
        )

    if args.data is not None:
        texts, labels = load_dataset(args.data)
    else:
        texts, labels = get_default_dataset()

    if args.predict:
        kw_clf = KeywordClassifier().fit(texts, labels)
        nb_clf = MultinomialNaiveBayes(alpha=args.alpha, ngram_range=(1, 2)).fit(texts, labels)
        hybrid_clf = HybridNewsClassifier(
            keyword_weight=args.keyword_weight,
            nb_alpha=args.alpha,
            ngram_range=(1, 2),
        ).fit(texts, labels)
        if args.save_model:
            nb_clf.save(args.save_model)
        print_prediction(args.predict, kw_clf, nb_clf, hybrid_clf)
        return 0

    kw_clf, nb_clf, hybrid_clf = run_evaluation(
        texts=texts,
        labels=labels,
        alpha=args.alpha,
        keyword_weight=args.keyword_weight,
        test_size=args.test_size,
        seed=args.seed,
    )

    if args.save_model:
        nb_clf.save(args.save_model)
        print(f"\nМоделът Multinomial Naive Bayes е записан в: {args.save_model}")

    if args.interactive:
        run_interactive(kw_clf, nb_clf, hybrid_clf)
    else:
        # Кратка демонстрация с 3 нови (невиждани при обучение) примера
        demo_samples = [
            "Българският тенисист спечели тежкия мач след тайбрек в третия сет и се класира за финала на турнира.",
            "Нов алгоритъм за машинно обучение намалява разхода на памет при обучение на невронни мрежи върху графични процесори.",
            "Софийската галерия откри изложба с картини и скулптури, придружена от вечерен камерен концерт.",
        ]
        print("\n=== Демонстрация върху нови (невиждани) статии ===")
        for sample in demo_samples:
            print_prediction(sample, kw_clf, nb_clf, hybrid_clf)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

