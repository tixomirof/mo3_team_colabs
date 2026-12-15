FROM python:3.11-slim

WORKDIR /app

# ffmpeg: decode browser webm/opus, build M4A/MP4 interview recording; LibreOffice: DOCX -> PDF reports (same as the notebook)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git ffmpeg libreoffice-writer-nogui fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch + torchaudio (ASR GigaAM v3 and TTS Silero run on CPU; the GPU stays with Ollama)
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch torchaudio

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ASR: GigaAM package (salute-developers); the v3_e2e_ctc checkpoint is downloaded to /models/gigaam (W:\aihr_models)
RUN pip install --no-cache-dir "gigaam @ git+https://github.com/salute-developers/GigaAM.git"

COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
