FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DEVICE=cpu
WORKDIR /app
COPY requirements.txt .
# Resolve the torch pair exclusively from the CPU index before enabling PyPI.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 spill
COPY main.py pipeline.py dataset.py characterize_spill.py drift_model.py ais_correlation.py rank_vessels.py ./
USER spill
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).close()"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
