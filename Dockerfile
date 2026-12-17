FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install "fastapi>=0.115,<1" "uvicorn>=0.30,<1" "huggingface_hub[hf_xet]==2.7.0" "hf_xet==1.8.2"

WORKDIR /app
COPY app/ /app/

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "/app"]
