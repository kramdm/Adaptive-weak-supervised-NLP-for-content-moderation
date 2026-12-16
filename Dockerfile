FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY modbot ./modbot
ARG WITH_OCR=1
RUN if [ "$WITH_OCR" = "1" ]; then \
        pip install --no-cache-dir "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu && \
        pip install --no-cache-dir ".[bot,ocr]"; \
    else pip install --no-cache-dir ".[bot]"; fi
ENV EMOJI_OCR=${WITH_OCR}
CMD ["python", "-m", "modbot"]
