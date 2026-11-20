
FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home neuralguard
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY --chown=neuralguard:neuralguard . .
USER neuralguard
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "dashboard:app", "--host", "0.0.0.0", "--port", "8000"]
