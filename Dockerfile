FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 BEACON_ENV=production
# Give memory back to the system between jobs and use one maths thread, so the app fits in 512 MB. Results do not change.
ENV MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536 MALLOC_MMAP_THRESHOLD_=65536 ARROW_DEFAULT_MEMORY_POOL=system OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ backend/
COPY demo_data/ demo_data/
COPY --from=web /web/dist web/dist
RUN useradd --create-home beacon
USER beacon
EXPOSE 8000
# One process only: progress of running jobs is kept in memory.
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
