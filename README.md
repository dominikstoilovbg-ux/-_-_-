# Класификатор на новини/статии (спорт, технологии, култура)

Проект на Python **без външни зависимости**, който класифицира български новини и статии в три категории — **спорт**, **технологии** и **култура** — с модерен уеб интерфейс (**Редакция AI**) и CLI приложение:

1. **Класификатор по ключови думи (`KeywordClassifier`)** — използва претеглен речник от корени и фрази с префиксно съвпадение за българските словоформи и softmax вероятности.
2. **Multinomial Naive Bayes (`MultinomialNaiveBayes`)** — класически вероятностен класификатор с униграми и биграми, Лапласово изглаждане (`alpha`) и логаритмични вероятности за числена стабилност.
3. **Хибриден класификатор (`HybridNewsClassifier`)** — комбинира прогнозите на двата метода с регулируеми тегла и автоматичен fallback към Naive Bayes при липса на ключови думи.

## Структура на проекта

```text
news-classifier/
├── main.py                              # CLI приложение + флаг --web за уеб интерфейса
├── web_server.py                        # Локален HTTP сървър и JSON API (само stdlib)
├── web/
│   ├── index.html                       # Модерен уеб интерфейс („Редакция AI“)
│   ├── styles.css                       # Тъмна/светла тема, динамични акценти и анимации
│   └── app.js                           # Интерактивна логика, графики, матрица и преобучение
├── news_classifier/
│   ├── __init__.py                      # Публичен API на пакета
│   ├── preprocessing.py                 # Токенизация, БГ стоп-думи, лек стеминг, n-грами
│   ├── dataset.py                       # Вграден датасет (90 БГ статии), CSV/JSON loader, split
│   ├── keyword_classifier.py            # Класификатор по претеглени ключови думи
│   ├── naive_bayes.py                   # Multinomial Naive Bayes + explain + save/load
│   ├── hybrid.py                        # Хибриден класификатор (ключови думи + NB)
│   └── evaluation.py                    # Accuracy, Precision, Recall, F1, Confusion Matrix, k-fold CV
└── tests/
    └── test_classifier.py               # Автоматизирани unit тестове
```

## Математически модел (Multinomial Naive Bayes)

За даден документ $d$ с честоти на думите $n(w, d)$ и клас $c \in \{\text{спорт}, \text{технологии}, \text{култура}\}$:

$$\log P(c \mid d) \propto \log P(c) + \sum_{w \in V} n(w, d) \log P(w \mid c)$$

където вероятността на дума $w$ в клас $c$ с Лапласово изглаждане $\alpha > 0$ е:

$$P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{\sum_{w' \in V} \text{count}(w', c) + \alpha |V|}$$

## Стъпки за стартиране в терминала

> Не се изисква `pip install` — проектът използва единствено стандартната библиотека на Python 3.10+.

### Стъпка 1: Отворете папката на проекта в терминала

```powershell
cd C:\Users\User\.gemini\antigravity\scratch\news-classifier
```

### Стъпка 2: Стартирайте уеб интерфейса (препоръчително)

```powershell
python web_server.py
```

*(или еквивалентно: `python main.py --web`)*

Браузърът ще се отвори автоматично на адрес **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.
За друг порт или без автоматично отваряне на браузъра:

```powershell
python web_server.py --port 8080 --no-browser
```

За спиране на сървъра натиснете `Ctrl + C` в терминала.

---

### Алтернативни CLI команди в терминала

#### 1. Пълна оценка, 5-кратна крос-валидация и демонстрация

```powershell
python main.py
```

#### 2. Класифициране на конкретна статия

```powershell
python main.py --predict "Нов смартфон с изкуствен интелект и 5G процесор беше представен на конференцията."
```

#### 3. Интерактивен режим в терминала

```powershell
python main.py --interactive
```

#### 4. Използване на собствен CSV или JSON файл

CSV файлът трябва да съдържа колони `text` и `label`, а JSON файлът — списък от обекти `[{"text": "...", "label": "..."}]`:

```powershell
python main.py --data my_articles.csv --alpha 0.5 --keyword-weight 0.3
```

#### 5. Стартиране на автоматизираните тестове

```powershell
python -m unittest discover -s tests -v
```
