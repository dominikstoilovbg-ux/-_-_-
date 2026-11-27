"""Предварителна обработка на български текст: токенизация, стоп-думи и лек стеминг."""

from __future__ import annotations

import re
from typing import Iterable

TOKEN_PATTERN = re.compile(r"[а-яА-Яa-zA-Z0-9]+")

# Често срещани български стоп-думи без тематична тежест
BG_STOPWORDS: frozenset[str] = frozenset(
    {
        "а", "ако", "ала", "бе", "без", "беше", "би", "бил", "била", "били",
        "било", "близо", "бъдат", "бъде", "бяха", "в", "вас", "ваш", "ваша",
        "вече", "взема", "ви", "вие", "винаги", "всички", "всичко", "всяка",
        "във", "въпреки", "върху", "ги", "го", "да", "дали", "до", "докато",
        "дори", "други", "е", "едва", "един", "една", "едно", "едни", "ей",
        "ето", "же", "за", "заради", "затова", "защо", "защото", "и", "из",
        "или", "им", "има", "имат", "иска", "й", "как", "каква", "какво",
        "както", "какъв", "като", "кога", "когато", "кого", "кой", "който",
        "колко", "която", "които", "къде", "където", "към", "ли", "макар",
        "ме", "между", "мен", "мене", "ми", "много", "могат", "може", "моят",
        "му", "на", "над", "назад", "най", "напред", "нас", "наш", "не",
        "него", "нея", "ни", "ние", "никой", "нито", "но", "някои", "някой",
        "няколко", "няма", "обаче", "около", "освен", "особено", "от",
        "отгоре", "отново", "още", "пак", "по", "повече", "под", "поне",
        "поради", "после", "почти", "пред", "преди", "през", "при", "просто",
        "първо", "са", "само", "се", "сега", "си", "след", "следва", "сме",
        "според", "сред", "срещу", "сте", "съм", "със", "също", "тази",
        "така", "такива", "такъв", "там", "твой", "те", "тези", "ти", "то",
        "това", "тогава", "този", "той", "толкова", "точно", "тук", "тъй",
        "тя", "тях", "у", "ха", "хе", "чрез", "че", "ще", "що", "щом", "я",
    }
)

# По-дългите окончания са първи, за да се премахват с приоритет (лек стеминг за БГ)
_BG_SUFFIXES: tuple[str, ...] = (
    "истите", "овете", "евете", "ията", "иите", "исти", "ичен", "ична",
    "ично", "ични", "ата", "ята", "ите", "ове", "еве", "ски", "ска",
    "ско", "ист", "ът", "ят", "та", "то", "те", "ия", "ии", "ие",
    "а", "я", "о", "е", "и", "у",
)


def tokenize(text: str) -> list[str]:
    """Разделя текста на малки букви и буквено-цифрови токени."""
    if not text:
        return []
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


def stem_bg(token: str) -> str:
    """Лек стеминг на български думи за обединяване на словоформи.

    Запазва минимум 4 символа на корена, за да се избегне прекомерно съкращаване.
    """
    if len(token) <= 4 or not ("а" <= token[0] <= "я"):
        return token
    for suffix in _BG_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def normalize_token(token: str, use_stemming: bool = True) -> str:
    """Нормализира единичен токен (малки букви + опционален стеминг)."""
    cleaned = token.strip().lower()
    if not cleaned:
        return ""
    return stem_bg(cleaned) if use_stemming else cleaned


def extract_ngrams(tokens: list[str], ngram_range: tuple[int, int] = (1, 1)) -> list[str]:
    """Генерира n-грами от списък с токени."""
    min_n, max_n = ngram_range
    if min_n < 1 or max_n < min_n:
        raise ValueError(f"Невалиден ngram_range: {ngram_range}")
    features: list[str] = []
    n_tokens = len(tokens)
    for n in range(min_n, max_n + 1):
        if n == 1:
            features.extend(tokens)
        else:
            for i in range(n_tokens - n + 1):
                features.append(" ".join(tokens[i : i + n]))
    return features


def preprocess_text(
    text: str,
    remove_stopwords: bool = True,
    use_stemming: bool = True,
    min_length: int = 2,
    ngram_range: tuple[int, int] = (1, 1),
    extra_stopwords: Iterable[str] = (),
) -> list[str]:
    """Пълен пайплайн за подготовка на текст за класификация."""
    stopwords = BG_STOPWORDS | frozenset(extra_stopwords) if remove_stopwords else frozenset()
    raw_tokens = tokenize(text)
    processed: list[str] = []
    for tok in raw_tokens:
        if len(tok) < min_length:
            continue
        if tok.isdigit():
            continue
        if tok in stopwords:
            continue
        norm = stem_bg(tok) if use_stemming else tok
        if len(norm) >= min_length:
            processed.append(norm)
    return extract_ngrams(processed, ngram_range=ngram_range)
