# hm_inference

Каркас проекта для стресс-тестов инференса рекомендаций на датасете **H&M Personalized Fashion Recommendations**.

Текущая реализация = **Этап 1 (наивный baseline)**:
- строковые `customer_id/article_id`;
- полная история покупок загружается в `pandas.DataFrame` в память FastAPI;
- поиск топа по всем товарам через полный перебор (`dot product`);
- синхронная ручка `POST /recommendations`;
- фильтрация купленного через pandas внутри веб-ручки.

## Структура

- `src/hm_inference/app.py` — FastAPI приложение.
- `src/hm_inference/inference/` — stores + ранкер (легко заменить на FAISS/Redis/async).
- `src/hm_inference/scripts/prepare_parquet.py` — конвертация Kaggle CSV -> parquet.
- `src/hm_inference/scripts/build_naive_embeddings.py` — сборка user/item эмбеддингов.
- `locust/locustfile.py` — нагрузочный сценарий.
- `deploy/prometheus/prometheus.yml` — скрейп метрик FastAPI.

## 1) Подготовка данных

Скопируй `.env.example` в `.env`:

```bash
cp .env.example .env
```

Установи зависимости:

```bash
poetry install
```

Сконвертируй Kaggle CSV в parquet (укажи путь к локальному Kaggle cache с файлами `articles.csv`, `customers.csv`, `transactions_train.csv`):

```bash
poetry run python -m hm_inference.scripts.prepare_parquet \
  --input-dir "/absolute/path/to/hm-kaggle-cache" \
  --output-dir data/processed
```

Построй наивные эмбеддинги:

```bash
poetry run python -m hm_inference.scripts.build_naive_embeddings \
  --transactions-parquet data/processed/transactions_train.parquet \
  --output-dir data/artifacts \
  --dim 64
```

Этот шаг также создает `data/artifacts/locust_customers.txt` — список реальных `customer_id` для нагрузки.

## 2) Запуск в Docker Compose

```bash
docker compose up --build
```

Сервисы:
- API: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`
- Метрики: `http://localhost:8000/metrics`
- Prometheus: `http://localhost:9090`
- Locust UI: `http://localhost:8089`

## 3) API

`POST /recommendations`

Пример тела:

```json
{
  "customer_id": "0000000000000000000000000000000000000000000000000000000000000000",
  "top_k": 10,
  "exclude_purchased": true
}
```

Пример ответа:

```json
{
  "customer_id": "...",
  "recommendations": [
    {"article_id": "123456789", "score": 2.135, "rank": 1},
    {"article_id": "998877665", "score": 2.011, "rank": 2}
  ]
}
```

## 4) Нагрузочное тестирование

Открой Locust UI, выбери:
- Users (конкурентные пользователи),
- Spawn rate,
- Host можно не трогать (задан в compose как `http://api:8000`).

По умолчанию Locust берет случайного пользователя из `data/artifacts/locust_customers.txt` на каждый запрос.

Рекомендуемые метрики:
- RPS;
- latency p95/p99;
- ошибки (`4xx/5xx`);
- CPU/Memory контейнера API.

Отчеты Locust сохраняются автоматически в `reports/`:
- `reports/locust_report.html`
- `reports/locust_stats.csv`, `reports/locust_failures.csv`, `reports/locust_exceptions.csv` (+ full history).

## Как расширять к Этапам 2-5

Точки замены уже выделены:
- `purchase_history_store.py` -> заменить pandas на dict / Redis;
- `embeddings_store.py` -> добавить int64-mapping и загрузку FAISS;
- `ranker.py` -> переключить DotProduct на FAISS index search;
- `api/routes.py` + `app.py` -> сделать `async` и перейти на `redis.asyncio`.
