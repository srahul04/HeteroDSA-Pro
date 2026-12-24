# HeteroDSA-Pro: Lightweight CPU-ready Docker image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source code
COPY config.py workloads.py hardware_engines.py profiler.py main.py server.py ./
COPY static ./static
COPY tests ./tests
COPY README.md ./

EXPOSE 8000

# Start FastAPI web server and print the exact browser URL for Windows/macOS/Linux
CMD ["sh", "-c", "echo '========================================' && echo '  HeteroDSA-Pro Web UI is READY!' && echo '  Open in browser: http://localhost:8000' && echo '  (Do NOT click http://0.0.0.0:8000)' && echo '========================================' && exec uvicorn server:app --host 0.0.0.0 --port 8000"]
