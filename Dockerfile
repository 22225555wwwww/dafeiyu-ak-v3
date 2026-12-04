FROM m.daocloud.io/docker.io/library/python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn \
    PYTHONPATH=/app \
    GAMEDATA_DIR=/app/gamedata \
    SKILLS_DIR=/app/skills \
    TZ=Asia/Shanghai

WORKDIR /app

RUN set -eux; \
    if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i 's|deb.debian.org|mirrors.tuna.tsinghua.edu.cn|g; s|security.debian.org|mirrors.tuna.tsinghua.edu.cn|g' /etc/apt/sources.list.d/debian.sources; \
    fi; \
    if [ -f /etc/apt/sources.list ]; then \
        sed -i 's|deb.debian.org|mirrors.tuna.tsinghua.edu.cn|g; s|security.debian.org|mirrors.tuna.tsinghua.edu.cn|g' /etc/apt/sources.list; \
    fi; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        adb \
        curl \
        tzdata \
        libgl1 \
        libglib2.0-0 \
        libgomp1; \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
        fastapi \
        "uvicorn[standard]" \
        pillow \
        opencv-python-headless \
        openai \
        pydantic \
        onnxruntime==1.23.2 \
        openvino

COPY ak_v3/ /app/ak_v3/
COPY kb/ /app/kb/
COPY skills/ /app/skills/
COPY data/ /app/gamedata/
COPY scripts/ /app/scripts/

EXPOSE 8765

CMD ["uvicorn", "ak_v3.web.app:app", "--host", "0.0.0.0", "--port", "8765", "--timeout-graceful-shutdown", "3"]
