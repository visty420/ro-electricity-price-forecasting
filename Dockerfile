FROM python:3.10-slim

WORKDIR /app

# git e necesar pentru instalarea epftoolbox direct din GitHub
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "scripts/fetch_ro_prices.py", "--help"]
