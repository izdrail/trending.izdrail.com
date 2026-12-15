# ---------- stage 1: frontend (web/ is owned by the frontend lane; skipped while it has no package.json)
FROM node:22-slim AS web
WORKDIR /web
COPY web/ ./
RUN if [ -f package.json ]; then npm ci && npm run build; else mkdir -p dist; fi

# ---------- stage 1b: Skraper CLI (sokomishalov/skraper, Apache-2.0), built from the pinned release tag
FROM maven:3.9-eclipse-temurin-17 AS skraper
RUN curl -fsSL https://github.com/sokomishalov/skraper/archive/refs/tags/0.14.0.tar.gz | tar xz -C /opt && mv /opt/skraper-0.14.0 /opt/skraper
WORKDIR /opt/skraper
RUN mvn -B -q -DskipTests -pl cli -am clean package && cp cli/target/cli.jar /cli.jar

# ---------- stage 2: API
FROM python:3.11-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUTH_COOKIE_SECURE=true \
    DATA_DIR=/data \
    DATABASE_URL=sqlite:////data/trends.db
WORKDIR /app

# JRE for the in-process Skraper CLI used by the Trading "News & chatter" collector
RUN apt-get update && apt-get install -y --no-install-recommends default-jre-headless \
    && rm -rf /var/lib/apt/lists/*
COPY --from=skraper /cli.jar /usr/local/skraper/cli.jar
RUN printf '#!/bin/sh\nexec java -Xmx256m -jar /usr/local/skraper/cli.jar "$@"\n' > /usr/local/bin/skraper && chmod +x /usr/local/bin/skraper

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py ./
COPY app ./app
COPY --from=web /web/dist ./web/dist

# History lives on the /data volume (Coolify persistent storage) and survives redeploys.
RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 1099
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:1099/healthz', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "1099"]
