FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf \
    FINRAG_DATA_DIR=/app/data

WORKDIR /app

# CPU-only torch keeps the image small; drop the index-url line for GPU builds.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

COPY app ./app
COPY .streamlit ./.streamlit
COPY data/universe.yaml ./data/universe.yaml
COPY data/samples ./data/samples

EXPOSE 8000 8501
CMD ["uvicorn", "finrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
