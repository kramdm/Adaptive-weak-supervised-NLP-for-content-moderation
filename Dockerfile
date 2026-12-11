FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY modbot ./modbot
RUN pip install --no-cache-dir ".[bot]"
CMD ["python", "-m", "modbot"]
