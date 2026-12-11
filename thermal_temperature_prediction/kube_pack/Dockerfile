FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV USE_GPU=1 WORKERS=4 PYTHONUNBUFFERED=1
CMD ["python", "run_all.py"]
