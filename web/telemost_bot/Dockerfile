# Изолированный бот Яндекс Телемоста для AI-HR: headless Chromium (Playwright) без окон на рабочем столе.
FROM mcr.microsoft.com/playwright/python:v1.49.1-noble
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TZ=Asia/Yekaterinburg
RUN pip install --break-system-packages "playwright==1.49.1" "fastapi>=0.110" "uvicorn>=0.29" "httpx>=0.27"
WORKDIR /bot
COPY hook.js bot.py guest_test.py ./
EXPOSE 8790
CMD ["python", "-m", "uvicorn", "bot:app", "--host", "0.0.0.0", "--port", "8790"]
