FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    && rm -rf /var/lib/apt/lists/*

COPY ./ui/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ./app.py .
COPY ./services/youtube_utils.py ./services/
COPY ./ui/ ./ui/
COPY ./coco_classes.py .

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]