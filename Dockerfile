FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-model.txt .
RUN pip install --no-cache-dir -r requirements-model.txt

COPY model ./model
COPY serve_app.py .

ENV MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
ENV PORT=8000

EXPOSE 8000

CMD uvicorn serve_app:app --host 0.0.0.0 --port ${PORT}
