FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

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
