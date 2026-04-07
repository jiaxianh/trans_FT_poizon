FROM python:3.11-slim

WORKDIR /app

# Install only serving dependencies (no GPU/training packages)
RUN pip install --no-cache-dir \
    fastapi>=0.111.0 \
    uvicorn[standard]>=0.30.0 \
    httpx>=0.27.0 \
    pydantic>=2.7.0 \
    pydantic-settings>=2.3.0 \
    redis>=5.0.0 \
    prometheus-fastapi-instrumentator>=7.0.0 \
    python-dotenv>=1.0.0

COPY serving/api/ ./serving/api/
COPY data/brand_name_map.json ./data/brand_name_map.json

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8080

CMD ["uvicorn", "serving.api.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "4"]
