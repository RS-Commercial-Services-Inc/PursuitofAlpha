FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements*.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt -c requirements-lock.txt
COPY . .
CMD ["python", "-m", "pipelines.full_pipeline"]

FROM base AS test
RUN python -m pip install --no-cache-dir -r requirements-dev.txt

FROM base AS runtime
