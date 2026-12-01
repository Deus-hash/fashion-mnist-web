# Fashion-MNIST Classifier Web App

Веб-сервис на FastAPI для загрузки и распознавания предметов одежды с помощью предобученной свёрточной нейросети (Fashion-MNIST).

## Локальный запуск

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Деплой на Railway

Репозиторий настроен для автоматического деплоя через `Dockerfile` и `railway.toml` (`/api/health`).
