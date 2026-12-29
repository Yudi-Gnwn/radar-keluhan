FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/app.py src/predict.py ./src/
COPY models ./models
RUN useradd --no-create-home layanan && mkdir /logs && chown layanan /logs
USER layanan
ENV MODEL_VERSION=kandidat LOG_PATH=/logs/prediksi.jsonl
VOLUME /logs
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "app:create_app", "--factory", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
