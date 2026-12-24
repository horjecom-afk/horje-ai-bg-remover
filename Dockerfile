FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    OPENBLAS_NUM_THREADS=1 \\
    OMP_NUM_THREADS=1 \\
    MKL_NUM_THREADS=1 \\
    NUMBA_NUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1

WORKDIR /srv/horje
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \\
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
