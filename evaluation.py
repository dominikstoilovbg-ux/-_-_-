"""Метрики за оценка на класификаторите и стратифицирана крос-валидация."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Protocol


class ClassifierProtocol(Protocol):
    def fit(self, texts: list[str], labels: list[str]) -> object: ...
    def predict_batch(self, texts: list[str]) -> list[str]: ...


@dataclass(frozen=True)
class ClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    macro_f1: float
    per_class: dict[str, ClassMetrics]
    confusion_matrix: dict[str, dict[str, int]]
    labels: list[str]
    total_samples: int


def evaluate_predictions(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str] | None = None,
) -> EvaluationResult:
    """Изчислява Accuracy, Precision, Recall, F1 и матрица на объркванията."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true и y_pred трябва да са непразни и с еднаква дължина.")

    classes = sorted(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    cm: dict[str, dict[str, int]] = {
        true_c: {pred_c: 0 for pred_c in classes} for true_c in classes
    }

    correct = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            correct += 1
        if yt in cm and yp in cm[yt]:
            cm[yt][yp] += 1

    per_class: dict[str, ClassMetrics] = {}
    for c in classes:
        tp = cm[c][c]
        fp = sum(cm[other][c] for other in classes if other != c)
        fn = sum(cm[c][other] for other in classes if other != c)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class[c] = ClassMetrics(precision, recall, f1, support)

    accuracy = correct / len(y_true)
    macro_f1 = sum(m.f1 for m in per_class.values()) / len(classes)
    return EvaluationResult(
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class=per_class,
        confusion_matrix=cm,
        labels=classes,
        total_samples=len(y_true),
    )


def evaluate_classifier(
    classifier: ClassifierProtocol,
    X_test: list[str],
    y_test: list[str],
    labels: list[str] | None = None,
) -> EvaluationResult:
    """Оценява вече обучен класификатор върху тестова извадка."""
    y_pred = classifier.predict_batch(X_test)
    return evaluate_predictions(y_test, y_pred, labels=labels)


def cross_validate(
    factory: Callable[[], ClassifierProtocol],
    texts: list[str],
    labels: list[str],
    k: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Стратифицирана k-кратна крос-валидация."""
    if k < 2:
        raise ValueError("k трябва да бъде поне 2.")

    rng = random.Random(seed)
    by_class: dict[str, list[int]] = {}
    for idx, label in enumerate(labels):
        by_class.setdefault(label, []).append(idx)

    folds: list[list[int]] = [[] for _ in range(k)]
    for cls in sorted(by_class):
        indices = by_class[cls][:]
        rng.shuffle(indices)
        for i, idx in enumerate(indices):
            folds[i % k].append(idx)

    accuracies: list[float] = []
    macro_f1s: list[float] = []

    for fold_idx in range(k):
        test_set = set(folds[fold_idx])
        X_train = [texts[i] for i in range(len(texts)) if i not in test_set]
        y_train = [labels[i] for i in range(len(labels)) if i not in test_set]
        X_test = [texts[i] for i in folds[fold_idx]]
        y_test = [labels[i] for i in folds[fold_idx]]

        model = factory()
        model.fit(X_train, y_train)
        res = evaluate_classifier(model, X_test, y_test, labels=sorted(by_class))
        accuracies.append(res.accuracy)
        macro_f1s.append(res.macro_f1)

    return {
        "mean_accuracy": sum(accuracies) / k,
        "mean_macro_f1": sum(macro_f1s) / k,
        "min_accuracy": min(accuracies),
        "max_accuracy": max(accuracies),
    }


def format_report(name: str, result: EvaluationResult) -> str:
    """Форматира четим отчет с метрики и матрица на объркванията."""
    lines = [
        f"=== {name} ===",
        f"Точност (Accuracy): {result.accuracy:.2%} | Macro F1: {result.macro_f1:.2%} (N={result.total_samples})",
        "",
        f"{'Категория':<14} {'Precision':>10} {'Recall':>10} {'F1-score':>10} {'Брой':>6}",
        "-" * 54,
    ]
    for label in result.labels:
        m = result.per_class[label]
        lines.append(
            f"{label:<14} {m.precision:>9.2%} {m.recall:>9.2%} {m.f1:>9.2%} {m.support:>6d}"
        )

    lines.append("")
    lines.append("Матрица на объркванията (редове = истински, колони = предсказани):")
    header = f"{'':<14}" + "".join(f"{c:>12}" for c in result.labels)
    lines.append(header)
    for true_c in result.labels:
        row = f"{true_c:<14}" + "".join(
            f"{result.confusion_matrix[true_c][pred_c]:>12d}" for pred_c in result.labels
        )
        lines.append(row)
    return "\n".join(lines)

