"""Класификатор на новини/статии по претеглени ключови думи."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .preprocessing import preprocess_text, tokenize

# Речник с ключови корени/думи и тегла за всяка категория.
# Използва се съвпадение по префикс (корен) и по фраза, за да се обхванат
# различните български словоформи (напр. "футбол" -> футбол, футболист, футболен).
DEFAULT_KEYWORDS: dict[str, dict[str, float]] = {
    "спорт": {
        "футбол": 2.5,
        "тенис": 2.5,
        "волейбол": 2.5,
        "баскетбол": 2.5,
        "щанг": 2.5,
        "бокс": 2.2,
        "гимнастик": 2.5,
        "лекоатлет": 2.5,
        "атлет": 2.0,
        "плув": 2.2,
        "колоезд": 2.5,
        "хандбал": 2.5,
        "сноуборд": 2.5,
        "скиор": 2.5,
        "слалом": 2.5,
        "греб": 2.0,
        "маратон": 2.5,
        "борб": 1.6,
        "стадион": 2.2,
        "мач": 2.2,
        "дерби": 2.5,
        "турнир": 2.0,
        "първенств": 2.0,
        "шампион": 2.2,
        "олимпийск": 2.2,
        "медал": 2.2,
        "титл": 2.0,
        "рекорд": 1.6,
        "гол": 2.2,
        "дузп": 2.5,
        "вратар": 2.5,
        "нападател": 2.2,
        "халф": 2.5,
        "треньор": 2.2,
        "наставник": 2.0,
        "отбор": 2.0,
        "клуб": 1.6,
        "лига": 2.0,
        "плейоф": 2.5,
        "полуфинал": 2.2,
        "четвъртфинал": 2.5,
        "финал": 1.5,
        "трансфер": 2.2,
        "картон": 2.0,
        "съдия": 1.8,
        "формула": 2.0,
        "пилот": 1.8,
        "нокаут": 2.5,
        "сервис": 2.0,
        "сет": 1.6,
        "бегач": 2.2,
        "регат": 2.2,
        "спорт": 2.5,
        "евролиг": 2.5,
    },
    "технологии": {
        "технолог": 2.5,
        "изкуствен интелект": 3.0,
        "машинно обучение": 3.0,
        "неврон": 2.5,
        "алгорит": 2.5,
        "софтуер": 2.5,
        "хардуер": 2.5,
        "процесор": 2.5,
        "микрочип": 2.5,
        "чип": 2.0,
        "полупроводник": 2.5,
        "смартфон": 2.5,
        "лаптоп": 2.5,
        "компют": 2.2,
        "суперкомпют": 2.5,
        "квантов": 2.2,
        "кюбит": 2.5,
        "сървър": 2.5,
        "облачн": 2.2,
        "киберсигур": 2.8,
        "уязвим": 2.2,
        "фишинг": 2.5,
        "криптир": 2.5,
        "парол": 2.0,
        "браузър": 2.5,
        "интернет": 2.2,
        "5g": 2.5,
        "робот": 2.5,
        "автопилот": 2.5,
        "електромобил": 2.2,
        "сензор": 2.2,
        "лидар": 2.5,
        "дисплей": 2.2,
        "oled": 2.5,
        "ssd": 2.5,
        "видеокарт": 2.5,
        "батери": 1.8,
        "приложен": 1.8,
        "програмир": 2.5,
        "програмист": 2.5,
        "код": 2.0,
        "python": 2.5,
        "api": 2.5,
        "devops": 2.5,
        "бъг": 2.2,
        "бъгов": 2.2,
        "актуализац": 1.8,
        "ъпдейт": 2.2,
        "блокчейн": 2.5,
        "чатбот": 2.5,
        "данни": 1.8,
        "база данни": 2.5,
        "операционна система": 2.8,
        "виртуална реалност": 2.8,
        "спътник": 2.0,
        "сателит": 2.2,
        "стартъп": 2.0,
        "електроник": 2.2,
        "цифров": 1.8,
        "автентикац": 2.5,
        "биометрич": 2.5,
        "микросървис": 2.5,
        "контейнер": 1.8,
        "gps": 2.2,
    },
    "култура": {
        "култур": 2.5,
        "теат": 2.5,
        "спектак": 2.5,
        "пиес": 2.5,
        "сценограф": 2.5,
        "актьор": 2.5,
        "режисьор": 2.5,
        "драматург": 2.5,
        "галери": 2.5,
        "изложб": 2.5,
        "експозиц": 2.2,
        "картин": 2.2,
        "скулптур": 2.5,
        "скулптор": 2.5,
        "художн": 2.5,
        "графика": 1.8,
        "кино": 2.5,
        "филм": 2.5,
        "кинофестивал": 2.8,
        "сценарист": 2.5,
        "филхармон": 2.5,
        "симфонич": 2.5,
        "концерт": 2.2,
        "диригент": 2.5,
        "оркест": 2.5,
        "рецитал": 2.5,
        "=опера": 2.4,
        "=операта": 2.4,
        "=опери": 2.4,
        "=оперите": 2.4,
        "оперн": 2.5,
        "оперет": 2.5,
        "балет": 2.5,
        "хореограф": 2.5,
        "музик": 2.2,
        "джаз": 2.5,
        "албум": 2.2,
        "композитор": 2.5,
        "пианист": 2.5,
        "цигулк": 2.5,
        "писател": 2.5,
        "роман": 2.2,
        "поези": 2.5,
        "литератур": 2.5,
        "книг": 2.2,
        "издателств": 2.2,
        "библиотек": 2.2,
        "автор": 1.6,
        "разказ": 1.8,
        "музей": 2.5,
        "археолог": 2.5,
        "мозаик": 2.5,
        "античн": 2.2,
        "стенопис": 2.5,
        "реставр": 2.2,
        "съкровищ": 2.0,
        "ръкопис": 2.5,
        "фолклор": 2.5,
        "ансамб": 1.5,
        "танц": 2.2,
        "носии": 2.5,
        "фестивал": 1.8,
        "изкуство": 2.5,
        "изкуства": 2.5,
        "фотограф": 2.2,
        "премиер": 1.8,
        "сцен": 1.8,
        "певец": 2.2,
        "певц": 2.2,
        "хор": 2.0,
        "бис": 2.0,
    },
}


@dataclass(frozen=True)
class KeywordMatch:
    """Информация за намерена ключова дума в текста."""

    category: str
    keyword: str
    matched_token: str
    weight: float


class KeywordClassifier:
    """Класификатор по ключови думи (лексикон с претеглени корени и фрази)."""

    def __init__(
        self,
        keywords: dict[str, dict[str, float]] | None = None,
        temperature: float = 1.5,
    ) -> None:
        source = keywords if keywords is not None else DEFAULT_KEYWORDS
        self.keywords: dict[str, dict[str, float]] = {
            cat: dict(words) for cat, words in source.items()
        }
        self.classes_: list[str] = sorted(self.keywords.keys())
        self.temperature = temperature

    def fit(self, texts: list[str], labels: list[str]) -> "KeywordClassifier":
        """No-op fit за съвместимост с интерфейса на статистическите класификатори."""
        if labels:
            known = sorted(set(labels) | set(self.keywords.keys()))
            for cat in known:
                self.keywords.setdefault(cat, {})
            self.classes_ = sorted(self.keywords.keys())
        return self

    def match_keywords(self, text: str) -> dict[str, list[KeywordMatch]]:
        """Открива всички съвпадения на ключови думи и фрази по категории."""
        lowered = text.lower()
        raw_tokens = tokenize(text)
        stemmed_tokens = preprocess_text(text, remove_stopwords=True, use_stemming=True)
        # Използваме двойки (оригинален токен, стем) за надеждно префиксно съвпадение
        all_tokens = raw_tokens + [t for t in stemmed_tokens if t not in raw_tokens]

        matches_by_cat: dict[str, list[KeywordMatch]] = {cat: [] for cat in self.classes_}

        for cat in self.classes_:
            lexicon = self.keywords.get(cat, {})
            for kw, weight in lexicon.items():
                kw_lower = kw.lower()
                if " " in kw_lower:
                    # Многословна фраза — търсим директно в текста
                    count = lowered.count(kw_lower)
                    for _ in range(count):
                        matches_by_cat[cat].append(
                            KeywordMatch(cat, kw, kw_lower, weight)
                        )
                else:
                    # Еднословна ключова дума/корен:
                    # - започваща с '=' или много къса (<= 3 символа) -> точно съвпадение
                    # - останалите -> префиксно съвпадение за обхващане на словоформи
                    exact_only = kw_lower.startswith("=") or len(kw_lower) <= 3
                    pattern = kw_lower[1:] if kw_lower.startswith("=") else kw_lower
                    for tok in raw_tokens:
                        matched = (
                            tok == pattern
                            if exact_only
                            else tok.startswith(pattern)
                        )
                        if matched:
                            matches_by_cat[cat].append(
                                KeywordMatch(cat, pattern, tok, weight)
                            )
            # Запазваме и fallback към стемираните токени само ако не е намерено директно
            _ = all_tokens  # запазено за евентуално разширение
        return matches_by_cat

    def score_text(self, text: str) -> dict[str, float]:
        """Изчислява сумарния тегловен резултат за всяка категория."""
        matches = self.match_keywords(text)
        return {
            cat: sum(m.weight for m in cat_matches)
            for cat, cat_matches in matches.items()
        }

    def predict_proba(self, text: str) -> dict[str, float]:
        """Преобразува тегловните оценки в вероятностно разпределение."""
        scores = self.score_text(text)
        total_score = sum(scores.values())
        if total_score == 0.0:
            uniform = 1.0 / len(self.classes_)
            return {cat: uniform for cat in self.classes_}

        # Softmax с температура за гладки и интерпретируеми вероятности
        max_s = max(scores.values())
        exps = {
            cat: math.exp((val - max_s) / self.temperature)
            for cat, val in scores.items()
        }
        denom = sum(exps.values())
        return {cat: exps[cat] / denom for cat in self.classes_}

    def predict(self, text: str) -> str:
        """Предсказва най-вероятната категория за единичен текст."""
        probs = self.predict_proba(text)
        return max(self.classes_, key=lambda c: (probs[c], c))

    def predict_batch(self, texts: list[str]) -> list[str]:
        """Предсказва категории за списък от текстове."""
        return [self.predict(t) for t in texts]

    def explain(self, text: str) -> dict[str, object]:
        """Връща подробно обяснение: намерени ключови думи, точки и вероятности."""
        matches = self.match_keywords(text)
        scores = {cat: round(sum(m.weight for m in ms), 3) for cat, ms in matches.items()}
        probs = self.predict_proba(text)
        predicted = max(self.classes_, key=lambda c: (probs[c], c))
        matched_summary = {
            cat: sorted({f"{m.matched_token} ({m.weight:g})" for m in ms})
            for cat, ms in matches.items()
            if ms
        }
        return {
            "prediction": predicted,
            "probabilities": probs,
            "scores": scores,
            "matched_keywords": matched_summary,
        }
