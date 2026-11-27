"""Уеб сървър (без външни зависимости) за визуалния интерфейс на класификатора."""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from news_classifier import (
    CATEGORIES,
    HybridNewsClassifier,
    KeywordClassifier,
    MultinomialNaiveBayes,
    cross_validate,
    evaluate_classifier,
    get_default_dataset,
    load_dataset,
    train_test_split,
)

WEB_DIR = Path(__file__).resolve().parent / "web"

DEMO_EXAMPLES: list[dict[str, str]] = [
    {
        "title": "Тенис финал",
        "category": "спорт",
        "text": "Българският тенисист спечели тежкия мач след тайбрек в третия сет и се класира за финала на турнира от сериите Мастърс.",
    },
    {
        "title": "ИИ и графични процесори",
        "category": "технологии",
        "text": "Нов алгоритъм за машинно обучение намалява разхода на памет при обучение на невронни мрежи върху облачни графични процесори.",
    },
    {
        "title": "Изложба и концерт",
        "category": "култура",
        "text": "Софийската художествена галерия откри изложба с картини и скулптури, придружена от вечерен камерен концерт на оркестъра.",
    },
    {
        "title": "Киберсигурност",
        "category": "технологии",
        "text": "Екип по киберсигурност откри критична уязвимост в уеб браузъра и пусна спешна софтуерна актуализация с подобрено криптиране.",
    },
    {
        "title": "Футболно дерби",
        "category": "спорт",
        "text": "Вратарят спаси дузпа в добавеното време на дербито и донесе победата за своя футболен клуб пред препълнения стадион.",
    },
    {
        "title": "Театрална премиера",
        "category": "култура",
        "text": "Народният театър представи премиерата на нова пиеса с впечатляваща сценография, режисура и бурно аплодирана актьорска игра.",
    },
    {
        "title": "Смесен казус (Спорт + Технологии)",
        "category": "спорт",
        "text": "Нови сензори и софтуер за анализ на данни помагат на треньора и футболистите да подобрят представянето си в мачовете от лигата.",
    },
]


class ClassifierService:
    """Потокобезопасен сервиз, който управлява моделите, метриките и датасета."""

    def __init__(
        self,
        texts: list[str],
        labels: list[str],
        alpha: float = 1.0,
        keyword_weight: float = 0.35,
        test_size: float = 0.2,
        seed: int = 42,
    ) -> None:
        self._lock = threading.RLock()
        self.texts = list(texts)
        self.labels = list(labels)
        self.alpha = float(alpha)
        self.keyword_weight = float(keyword_weight)
        self.test_size = float(test_size)
        self.seed = int(seed)
        self._metrics_cache: dict[tuple[float, float, int], dict[str, Any]] = {}
        self._fit_models()

    def _fit_models(self) -> None:
        self.kw_clf = KeywordClassifier().fit(self.texts, self.labels)
        self.nb_clf = MultinomialNaiveBayes(
            alpha=self.alpha, ngram_range=(1, 2)
        ).fit(self.texts, self.labels)
        self.hybrid_clf = HybridNewsClassifier(
            keyword_weight=self.keyword_weight,
            nb_alpha=self.alpha,
            ngram_range=(1, 2),
        ).fit(self.texts, self.labels)

    def _get_models_for_params(
        self, alpha: float, keyword_weight: float
    ) -> tuple[KeywordClassifier, MultinomialNaiveBayes, HybridNewsClassifier]:
        alpha = max(0.05, min(5.0, float(alpha)))
        keyword_weight = max(0.0, min(1.0, float(keyword_weight)))
        if abs(alpha - self.alpha) < 1e-9 and abs(keyword_weight - self.keyword_weight) < 1e-9:
            return self.kw_clf, self.nb_clf, self.hybrid_clf

        nb_clf = (
            self.nb_clf
            if abs(alpha - self.alpha) < 1e-9
            else MultinomialNaiveBayes(alpha=alpha, ngram_range=(1, 2)).fit(
                self.texts, self.labels
            )
        )
        hybrid_clf = HybridNewsClassifier(
            keyword_weight=keyword_weight,
            nb_alpha=alpha,
            ngram_range=(1, 2),
            keyword_classifier=self.kw_clf,
            nb_classifier=nb_clf,
        )
        hybrid_clf.classes_ = sorted(
            set(self.kw_clf.classes_) | set(nb_clf.classes_)
        )
        return self.kw_clf, nb_clf, hybrid_clf

    def classify(
        self,
        text: str,
        alpha: float | None = None,
        keyword_weight: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            eff_alpha = self.alpha if alpha is None else max(0.05, min(5.0, float(alpha)))
            eff_kw = (
                self.keyword_weight
                if keyword_weight is None
                else max(0.0, min(1.0, float(keyword_weight)))
            )
            kw_clf, nb_clf, hybrid_clf = self._get_models_for_params(eff_alpha, eff_kw)

            kw_info = kw_clf.explain(text)
            nb_info = nb_clf.explain(text, top_k=8)
            hyb_info = hybrid_clf.explain(text)

            raw_matches = kw_clf.match_keywords(text)
            highlights: list[dict[str, Any]] = []
            seen_pairs: set[tuple[str, str]] = set()
            for cat, match_list in raw_matches.items():
                for m in match_list:
                    key = (cat, m.matched_token)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        highlights.append(
                            {
                                "category": cat,
                                "token": m.matched_token,
                                "keyword": m.keyword,
                                "weight": m.weight,
                            }
                        )

            kw_fallback = sum(kw_info["scores"].values()) == 0.0
            return {
                "text": text,
                "params": {
                    "alpha": round(eff_alpha, 2),
                    "keyword_weight": round(eff_kw, 2),
                    "nb_weight": round(1.0 - eff_kw, 2),
                    "used_nb_fallback": kw_fallback,
                },
                "hybrid": {
                    "prediction": hyb_info["prediction"],
                    "probabilities": hyb_info["probabilities"],
                },
                "keyword": {
                    "prediction": kw_info["prediction"],
                    "probabilities": kw_info["probabilities"],
                    "scores": kw_info["scores"],
                    "matched_keywords": kw_info["matched_keywords"],
                    "highlights": highlights,
                },
                "naive_bayes": {
                    "prediction": nb_info["prediction"],
                    "probabilities": nb_info["probabilities"],
                    "matched_vocab_features": nb_info["matched_vocab_features"],
                    "top_contributors": [
                        {"feature": feat, "score": score}
                        for feat, score in nb_info["top_contributors"]
                    ],
                },
            }

    def get_metrics(
        self,
        alpha: float | None = None,
        keyword_weight: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            eff_alpha = round(
                self.alpha if alpha is None else max(0.05, min(5.0, float(alpha))), 2
            )
            eff_kw = round(
                self.keyword_weight
                if keyword_weight is None
                else max(0.0, min(1.0, float(keyword_weight))),
                2,
            )
            cache_key = (eff_alpha, eff_kw, len(self.texts))
            if cache_key in self._metrics_cache:
                return self._metrics_cache[cache_key]

            X_train, X_test, y_train, y_test = train_test_split(
                self.texts,
                self.labels,
                test_size=self.test_size,
                seed=self.seed,
                stratify=True,
            )

            kw_eval_clf = KeywordClassifier().fit(X_train, y_train)
            nb_eval_clf = MultinomialNaiveBayes(
                alpha=eff_alpha, ngram_range=(1, 2)
            ).fit(X_train, y_train)
            hyb_eval_clf = HybridNewsClassifier(
                keyword_weight=eff_kw, nb_alpha=eff_alpha, ngram_range=(1, 2)
            ).fit(X_train, y_train)

            models_spec = [
                ("hybrid", "Хибриден модел", hyb_eval_clf, lambda: HybridNewsClassifier(keyword_weight=eff_kw, nb_alpha=eff_alpha, ngram_range=(1, 2))),
                ("naive_bayes", "Multinomial Naive Bayes", nb_eval_clf, lambda: MultinomialNaiveBayes(alpha=eff_alpha, ngram_range=(1, 2))),
                ("keyword", "Ключови думи", kw_eval_clf, lambda: KeywordClassifier()),
            ]

            models_report: dict[str, Any] = {}
            for key, label, fitted_clf, factory in models_spec:
                eval_res = evaluate_classifier(fitted_clf, X_test, y_test)
                cv_res = cross_validate(factory, self.texts, self.labels, k=5, seed=self.seed)
                models_report[key] = {
                    "id": key,
                    "name": label,
                    "holdout": {
                        "accuracy": eval_res.accuracy,
                        "macro_f1": eval_res.macro_f1,
                        "total_samples": eval_res.total_samples,
                        "labels": eval_res.labels,
                        "per_class": {
                            c: {
                                "precision": m.precision,
                                "recall": m.recall,
                                "f1": m.f1,
                                "support": m.support,
                            }
                            for c, m in eval_res.per_class.items()
                        },
                        "confusion_matrix": eval_res.confusion_matrix,
                    },
                    "cross_validation": cv_res,
                }

            _, full_nb, _ = self._get_models_for_params(eff_alpha, eff_kw)
            top_feats = {
                cat: [{"feature": f, "score": s} for f, s in items]
                for cat, items in full_nb.top_features(n=10).items()
            }

            class_counts: dict[str, int] = {}
            for lbl in self.labels:
                class_counts[lbl] = class_counts.get(lbl, 0) + 1

            payload = {
                "dataset": {
                    "total": len(self.texts),
                    "train_size": len(X_train),
                    "test_size": len(X_test),
                    "vocab_size": len(full_nb.vocab_),
                    "class_counts": class_counts,
                },
                "params": {
                    "alpha": eff_alpha,
                    "keyword_weight": eff_kw,
                    "seed": self.seed,
                },
                "models": models_report,
                "top_features": top_feats,
            }
            self._metrics_cache[cache_key] = payload
            return payload

    def get_dataset_payload(self) -> dict[str, Any]:
        with self._lock:
            articles = [
                {"id": idx + 1, "text": text, "label": label}
                for idx, (text, label) in enumerate(zip(self.texts, self.labels))
            ]
            counts: dict[str, int] = {}
            for lbl in self.labels:
                counts[lbl] = counts.get(lbl, 0) + 1
            return {
                "total": len(articles),
                "categories": sorted(set(self.labels) | set(CATEGORIES)),
                "counts": counts,
                "articles": articles,
            }

    def add_article(self, text: str, label: str) -> dict[str, Any]:
        cleaned_text = text.strip()
        cleaned_label = label.strip().lower()
        if not cleaned_text or len(cleaned_text) < 10:
            raise ValueError("Текстът трябва да съдържа поне 10 символа.")
        valid_categories = set(self.labels) | set(CATEGORIES)
        if cleaned_label not in valid_categories:
            raise ValueError(
                f"Невалидна категория '{cleaned_label}'. Изберете от: {', '.join(sorted(valid_categories))}."
            )
        with self._lock:
            self.texts.append(cleaned_text)
            self.labels.append(cleaned_label)
            self._metrics_cache.clear()
            self._fit_models()
            return {
                "id": len(self.texts),
                "text": cleaned_text,
                "label": cleaned_label,
                "total": len(self.texts),
                "vocab_size": len(self.nb_clf.vocab_),
            }


def create_handler(service: ClassifierService) -> type[BaseHTTPRequestHandler]:
    """Създава HTTP handler клас, обвързан с дадената инстанция на сервиза."""

    class NewsClassifierHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # По-чист лог в терминала само при грешки или API заявки
            status_code = args[1] if len(args) > 1 else ""
            if str(status_code).startswith(("4", "5")):
                super().log_message(format, *args)

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("Невалиден размер на заявката.")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Очаква се JSON обект.")
            return data

        def _serve_static(self, rel_path: str) -> None:
            if rel_path in ("", "/"):
                target = WEB_DIR / "index.html"
            else:
                safe_rel = rel_path.lstrip("/")
                target = (WEB_DIR / safe_rel).resolve()
                if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
                    self._send_json({"error": "Ресурсът не е намерен."}, HTTPStatus.NOT_FOUND)
                    return

            content_type, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".css":
                content_type = "text/css; charset=utf-8"
            elif target.suffix == ".js":
                content_type = "application/javascript; charset=utf-8"
            elif target.suffix == ".html":
                content_type = "text/html; charset=utf-8"
            elif not content_type:
                content_type = "application/octet-stream"

            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                self._send_json({"status": "ok"})
                return
            if path == "/api/examples":
                self._send_json({"examples": DEMO_EXAMPLES})
                return
            if path == "/api/dataset":
                self._send_json(service.get_dataset_payload())
                return
            if path == "/api/metrics":
                query_params: dict[str, str] = {}
                if parsed.query:
                    for part in parsed.query.split("&"):
                        if "=" in part:
                            k, v = part.split("=", 1)
                            query_params[k] = v
                try:
                    alpha = float(query_params["alpha"]) if "alpha" in query_params else None
                    kw = (
                        float(query_params["keyword_weight"])
                        if "keyword_weight" in query_params
                        else None
                    )
                    self._send_json(service.get_metrics(alpha=alpha, keyword_weight=kw))
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._serve_static(path)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/classify":
                try:
                    body = self._read_json_body()
                    text = str(body.get("text", "")).strip()
                    if not text:
                        self._send_json(
                            {"error": "Моля, въведете текст за класификация."},
                            HTTPStatus.BAD_REQUEST,
                        )
                        return
                    alpha = body.get("alpha")
                    kw = body.get("keyword_weight")
                    result = service.classify(
                        text=text,
                        alpha=float(alpha) if alpha is not None else None,
                        keyword_weight=float(kw) if kw is not None else None,
                    )
                    self._send_json(result)
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/dataset":
                try:
                    body = self._read_json_body()
                    added = service.add_article(
                        text=str(body.get("text", "")),
                        label=str(body.get("label", "")),
                    )
                    self._send_json(added, HTTPStatus.CREATED)
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"error": "Непознат API адрес."}, HTTPStatus.NOT_FOUND)

    return NewsClassifierHandler


def start_web_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    data_path: Path | None = None,
    alpha: float = 1.0,
    keyword_weight: float = 0.35,
    open_browser: bool = True,
) -> int:
    """Стартира локалния уеб сървър за класификатора."""
    if data_path is not None:
        texts, labels = load_dataset(data_path)
    else:
        texts, labels = get_default_dataset()

    service = ClassifierService(
        texts=texts,
        labels=labels,
        alpha=alpha,
        keyword_weight=keyword_weight,
    )
    handler_cls = create_handler(service)
    server = ThreadingHTTPServer((host, port), handler_cls)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"

    print("\n" + "═" * 64)
    print("  ✦ РЕДАКЦИЯ AI · Класификатор на новини (Уеб интерфейс)")
    print("═" * 64)
    print(f"  Адрес:     {url}")
    print(f"  Датасет:   {len(texts)} статии ({len(service.nb_clf.vocab_)} n-грами в речника)")
    print(f"  Параметри: alpha={alpha} | keyword_weight={keyword_weight}")
    print("  Спиране:   Ctrl + C")
    print("═" * 64 + "\n")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСървърът беше спрян. Довиждане!")
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Уеб интерфейс за класификатора на новини/статии (спорт, технологии, култура)."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Хост адрес (по подразбиране: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Порт (по подразбиране: 8000).")
    parser.add_argument("--data", type=Path, default=None, help="Път до собствен CSV или JSON датасет.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Лапласово изглаждане alpha (по подразбиране: 1.0).")
    parser.add_argument("--keyword-weight", type=float, default=0.35, help="Тегло на ключовите думи [0..1].")
    parser.add_argument("--no-browser", action="store_true", help="Не отваря браузъра автоматично.")
    return parser


def main(argv: list[str] | None = None) -> int:
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    return start_web_server(
        host=args.host,
        port=args.port,
        data_path=args.data,
        alpha=args.alpha,
        keyword_weight=args.keyword_weight,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    raise SystemExit(main())

