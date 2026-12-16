FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WIFITWIN_HOST=0.0.0.0 WIFITWIN_PORT=8000
WORKDIR /app
COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
# Render injects PORT (default 10000); probe whichever port the server really uses.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import os, urllib.request; port = os.environ.get('PORT') or os.environ.get('WIFITWIN_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=3)"
CMD ["python", "-m", "api.server"]
