FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Copy metadata and source first to leverage dependency caching
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -e ".[all]"

# During development, project root is mounted to /app via docker-compose
COPY . .

CMD ["pytest", "-v"]
