FROM python:3.11-slim
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY requirements.txt schrodinger_bridge_daemon.py ./
RUN pip install --no-cache-dir -r requirements.txt
USER appuser
EXPOSE 8765
CMD ["python", "schrodinger_bridge_daemon.py", "--host", "127.0.0.1", "--port", "8765"]
