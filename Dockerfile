# ============================================================
# AcademicMind Docker 部署
#
# 构建: docker build -t academicmind .
# 运行: docker-compose up -d
# ============================================================

FROM python:3.10-slim

LABEL maintainer="AcademicMind"
LABEL description="Knowledge Graph-Enhanced Academic Paper QA System"

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY academic_mind/ ./academic_mind/
COPY scripts/ ./scripts/
COPY config.yaml .

# 创建数据目录
RUN mkdir -p data/papers data/processed eval/results working_dir

# 暴露 Gradio 默认端口
EXPOSE 7860

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860 || exit 1

# 默认启动 Web 界面
CMD ["python", "scripts/run_app.py"]
