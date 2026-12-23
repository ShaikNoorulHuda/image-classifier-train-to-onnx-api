# Serving image: onnxruntime + FastAPI only, no PyTorch (~10x smaller than a torch image).
FROM python:3.12-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY imgclf/__init__.py imgclf/preprocess.py imgclf/api.py imgclf/
COPY artifacts/model.int8.onnx artifacts/labels.json artifacts/
EXPOSE 8000
USER nobody
CMD ["uvicorn", "imgclf.api:app", "--host", "0.0.0.0", "--port", "8000"]
