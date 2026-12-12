FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY configs /app/configs
COPY scripts /app/scripts
COPY docs /app/docs

RUN pip install --no-cache-dir -e ".[demo,eval,data]"

# Download commercial-safe Apache-2.0 Koochik/Rizeh weights + Silero VAD + ResNet34 speaker model at build time
RUN python -c "\
from pathlib import Path; \
from huggingface_hub import hf_hub_download; \
import shutil; \
kdir = Path('checkpoints/koochik-0.9-base'); kdir.mkdir(parents=True, exist_ok=True); \
shutil.copy2(hf_hub_download('Reza2kn/Shenava-Koochik-0.9', 'shenava-koochik-0.9.nemo'), kdir / 'shenava-koochik-0.9.nemo'); \
sdir = Path('checkpoints/speaker'); sdir.mkdir(parents=True, exist_ok=True); \
shutil.copy2(hf_hub_download('csukuangfj/speaker-embedding-models', 'wespeaker_en_voxceleb_resnet34_LM.onnx'), sdir / 'wespeaker_en_voxceleb_resnet34_LM.onnx'); \
shutil.copy2(hf_hub_download('csukuangfj/speaker-embedding-models', 'campplus.onnx'), sdir / 'campplus.onnx'); \
shutil.copy2(hf_hub_download('k2-fsa/sherpa-onnx-vad', 'silero_vad.onnx'), sdir / 'silero_vad.onnx')"

EXPOSE 7860
CMD ["python", "scripts/run_web.py", "--host", "0.0.0.0", "--port", "7860"]
