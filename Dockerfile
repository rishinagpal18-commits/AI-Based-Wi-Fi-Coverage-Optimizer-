# Render builds ./Dockerfile from the repository root by default. The app now
# lives in AI-based-Wifi-Coverage-Optimizer-main/AI-based-Wifi-Coverage-Optimizer-main/, so this file builds that
# folder. It is equivalent to AI-based-Wifi-Coverage-Optimizer-main/AI-based-Wifi-Coverage-Optimizer-main/Dockerfile,
# which is still used if Render's "Root Directory" is set to that folder.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WIFITWIN_HOST=0.0.0.0 WIFITWIN_PORT=8000
WORKDIR /app
COPY AI-based-Wifi-Coverage-Optimizer-main/AI-based-Wifi-Coverage-Optimizer-main/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY AI-based-Wifi-Coverage-Optimizer-main/AI-based-Wifi-Coverage-Optimizer-main/ ./
EXPOSE 8000
# Render injects PORT (default 10000); probe whichever port the server really uses.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import os, urllib.request; port = os.environ.get('PORT') or os.environ.get('WIFITWIN_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=3)"
CMD ["python", "-m", "api.server"]
