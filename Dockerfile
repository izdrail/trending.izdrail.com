# ------------------------------------------------------------
# Base image (stable, supports Chromium + JDK + tooling)
# ------------------------------------------------------------
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# ------------------------------------------------------------
# System dependencies
# ------------------------------------------------------------
RUN apt update && apt install -y \
    curl \
    wget \
    git \
    build-essential \
    software-properties-common \
    mlocate \
    net-tools \
    ffmpeg \
    chromium-browser \
    openjdk-17-jdk \
    maven \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------------
# Install Python 3.11
# ------------------------------------------------------------
RUN add-apt-repository ppa:deadsnakes/ppa -y && \
    apt update && apt install -y python3.11 python3.11-venv python3.11-distutils && \
    ln -s /usr/bin/python3.11 /usr/bin/python

# ------------------------------------------------------------
# Install Node.js + npm (LTS)
# ------------------------------------------------------------
RUN curl -fsSL https://deb.nodesource.com/setup_lts.x | bash - && \
    apt install -y nodejs && \
    npm install -g npm

# ------------------------------------------------------------
# Workdir + virtual environment
# ------------------------------------------------------------
WORKDIR /app
RUN python -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

# ------------------------------------------------------------
# Install Python dependencies
# ------------------------------------------------------------

COPY ./requirements.txt /home/trending/requirements.txt
RUN pip3 install --no-cache-dir --upgrade -r /home/trending/requirements.txt \
    && pip3 install trendspy justext text2emotion pymupdf4llm python-multipart sqlalchemy spacy spacy-llm yake fastapi_versioning tls_client uvicorn gnews \
    && python3 -m nltk.downloader -d /usr/local/share/nltk_data wordnet punkt stopwords vader_lexicon \
    && python3 -m spacy download en_core_web_md \
    && python3 -m textblob.download_corpora
# ------------------------------------------------------------
# Copy application code
# ------------------------------------------------------------
COPY . .

# ------------------------------------------------------------
# Run command
# ------------------------------------------------------------
CMD ["python", "main.py"]
