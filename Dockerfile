# Docker image for the Zurich Footfall Forecast dashboard.
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY config ./config

RUN uv sync --locked --no-dev

EXPOSE 8080

CMD ["sh", "-c", "exec uv run --no-sync streamlit run src/footfall/app.py --server.address=0.0.0.0 --server.port=${PORT:-8080} --server.headless=true"]