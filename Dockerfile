FROM python:3.10-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -e ".[dev,eval]"
COPY configs/ configs/
COPY src/ src/
COPY tests/ tests/
CMD ["pytest"]
