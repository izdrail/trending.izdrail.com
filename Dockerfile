# ---------- stage 1: frontend (web/ is owned by the frontend lane; skipped while it has no package.json)
FROM node:22-slim AS web
WORKDIR /web
COPY web/ ./
RUN if [ -f package.json ]; then npm ci && npm run build; else mkdir -p dist; fi

# ---------- stage 2: API
FROM python:3.11-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    DATABASE_URL=sqlite:////data/trends.db
WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py ./
COPY app ./app
COPY static ./static
COPY --from=web /web/dist ./web/dist

# History lives on the /data volume (Coolify persistent storage) and survives redeploys.
RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 1099
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:1099/healthz', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "1099"]
