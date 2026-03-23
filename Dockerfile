FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

# 避免交互式安装提示
ENV DEBIAN_FRONTEND=noninteractive

# 安装 Python 3.11 和必要的系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
    libsdl2-2.0-0 \
    libsdl2-image-2.0-0 \
    libsdl2-mixer-2.0-0 \
    libsdl2-ttf-2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 设置 python3.11 为默认 python
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

WORKDIR /app

# 安装 Python 依赖
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 默认运行 Phase 1 vs Phase 2 对照实验
CMD ["python3", "experiment_compare.py", "--episodes", "200", "--seed", "42"]
