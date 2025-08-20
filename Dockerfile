FROM pytorch/pytorch:2.7.0-cuda11.8-cudnn9-runtime

ENV YOLO_CONFIG_DIR=/tmp/Ultralytics
RUN mkdir -p /tmp/Ultralytics

RUN apt-get update && apt-get install -y \
    python3-pip wget tar \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgtk2.0-dev \
    libgtk-3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp

RUN wget -q https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz && \
    tar -xJf ffmpeg-release-amd64-static.tar.xz && \
    cp ffmpeg-*-amd64-static/ffmpeg /usr/local/bin/ && \
    cp ffmpeg-*-amd64-static/ffprobe /usr/local/bin/ && \
    chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY libopenh264-1.8.0-linux64.4.so /usr/lib/x86_64-linux-gnu/libopenh264.so.6

COPY app.py .
COPY coco_classes.py .
COPY services/ ./services/
COPY ui/ ./ui/
COPY core/ ./core/

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]