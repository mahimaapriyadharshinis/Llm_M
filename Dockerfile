FROM python:3.11-slim

WORKDIR /app

# The web UI only needs CPU inference, but a plain `pip install torch` pulls the
# full CUDA build and ~1GB+ of NVIDIA libraries neither this container nor most
# deploy targets (e.g. Render's free tier) have a GPU to use. Install the CPU-only
# wheel instead, and skip PyQt5 entirely -- it's only used by src/gui_app.py, a
# local desktop GUI that has no place in a server container.
COPY requirements.txt .
RUN grep -v -E "^torch|^PyQt5" requirements.txt > /tmp/requirements-docker.txt \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r /tmp/requirements-docker.txt

COPY pyproject.toml .
COPY src/ src/
COPY webui/ webui/
COPY data/ data/

RUN pip install --no-cache-dir --no-deps -e .

# model_checkpoint.pt / bpe_tokenizer.pkl are trained artifacts, not baked into the
# image. Either train inside a running container (python src/train.py) or bind-mount
# them from the host at the paths below so they persist across rebuilds -- see README.

EXPOSE 5000
CMD ["python", "webui/app.py"]
