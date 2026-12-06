FROM python:3.12.7-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Runs the full invariant suite, then the end-to-end demo on data/ (well under 3 minutes)
CMD ["sh", "-c", "python -m pytest -q && python -m yubi_bonds demo"]
