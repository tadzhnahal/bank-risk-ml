# Bank Risk ML

Групповой проект по машинному обучению (MDS, НИУ ВШЭ, 2025-26).

## О проекте

Банк «Джонни ДоДепп» хочет управлять денежными потерями через две связанные модели:
1. **Кредитный риск** — предсказание дефолта по новой заявке на кредит.
2. **Антифрод** — выявление мошеннических транзакций по карте.

Обе задачи — бинарная классификация, обе закрывают разные источники потерь банка и образуют единый риск-конвейер.

## Источники данных

- Home Credit Default Risk: https://www.kaggle.com/competitions/home-credit-default-risk
- Credit Card Fraud Detection (ULB): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Архивы датасетов выложены в GitHub Releases этого репозитория: https://github.com/tadzhnahal/bank-risk-ml/releases/tag/v1.0

При первом запуске `data_preparation.ipynb` они автоматически скачиваются — никаких аккаунтов Kaggle, токенов и ручных действий не требуется.

## Структура проекта

```
bank-risk-ml/
├── README.md
├── .gitignore
├── data/
│   ├── raw/              # zip-архивы + распакованные csv (создаются при запуске)
│   └── processed/        # parquet-файлы (генерятся блоком 1)
├── models/               # joblib-объекты (генерятся блоком 1)
├── notebooks/
│   ├── data_preparation.ipynb   # блок 1: скачивание + предобработка
│   └── eda.ipynb                # блок 2: EDA и FE
└── reports/              # html-отчёты профайлинга (пока не используется)
```

## Как запустить

### Подготовка окружения

Все зависимости перечислены в [requirements.txt](requirements.txt). Установка одной командой:

```bash
pip install -r requirements.txt
```

Рекомендуется делать это в свежем виртуальном окружении:

```bash
python -m venv .venv
source .venv/bin/activate   # на Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Запуск

1. Открой `notebooks/data_preparation.ipynb` и прогони все ячейки — он скачает оба zip-архива из GitHub Releases в `data/raw/`, распакует нужные csv, сделает train/test split, заполнит пропуски, закодирует категории, отмасштабирует и сохранит результаты в `data/processed/` + скейлеры/правила в `models/`.
2. Открой `notebooks/eda.ipynb` и прогони все ячейки — он прочитает паркетники, сделает EDA через ydata-profiling, корреляционный анализ, PCA/UMAP, добавит доменные признаки.

При повторном запуске архивы и csv не перекачиваются — ячейка проверяет, есть ли они уже в `data/raw/`.

## Распределение работ по команде

- **Блок 1** (data_preparation) — постановка задач, загрузка, предобработка, split, кодирование, масштабирование, сохранение артефактов.
- **Блок 2** (eda) — глубокий EDA, корреляции, понижение размерности, feature engineering.
- **Блок 3** (models) — классические ML-модели, сравнительный анализ через Optuna.
- **Блок 4** (neural_networks) — нейросети (MLP, TabNet, Autoencoder), SHAP, бизнес-симуляция, сборка презентации.
