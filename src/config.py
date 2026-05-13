"""
统一配置加载模块

功能：从 config.yaml 读取所有配置项，提供类型化的访问接口。
所有 step 文件应通过此模块读取配置，不再硬编码。

用法：
    from src.config import config
    llm_model = config.llm_model
"""

import os
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ── 配置数据类 ──────────────────────────────────────────────

@dataclass
class ModelConfig:
    llm: str = "qwen2.5:14b"
    llm_fallback: str = "qwen2.5:7b"
    embedding: str = "bge-m3"
    embedding_dim: int = 1024


@dataclass
class OllamaConfig:
    host: str = "http://localhost:11434"
    num_parallel: int = 1
    max_retries: int = 3
    timeout: int = 300


@dataclass
class LightRAGConfig:
    working_dir: str = "./working_dir"
    chunk_token_size: int = 400
    chunk_overlap_token_size: int = 50
    entity_extract_max_tokens: int = 2048
    llm_model_max_async: int = 2
    embedding_batch_num: int = 8
    embedding_func_max_async: int = 4


@dataclass
class BuildConfig:
    max_chunk_chars: int = 4000
    max_retries: int = 3
    timeout_seconds: int = 600
    chunk_sleep: int = 4
    doc_sleep: int = 10
    retry_delay: int = 10


@dataclass
class NaiveRAGConfig:
    chunk_size: int = 2400
    chunk_overlap: int = 400
    top_k: int = 5
    embedding_batch_size: int = 20


@dataclass
class PathsConfig:
    papers_dir: str = "data/papers"
    processed_dir: str = "data/processed"
    questions_file: str = "eval/questions.json"
    results_dir: str = "eval/results"


@dataclass
class EvaluationConfig:
    modes: list = field(default_factory=lambda: ["naive", "local", "global", "mix"])
    llm_judge_enabled: bool = False
    llm_judge_model: str = "qwen2.5:7b"


@dataclass
class WebConfig:
    host: str = "0.0.0.0"
    port: int = 7860
    share: bool = False
    title: str = "AcademicMind"


@dataclass
class AppConfig:
    """应用总配置"""
    models: ModelConfig = field(default_factory=ModelConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    lightrag: LightRAGConfig = field(default_factory=LightRAGConfig)
    build: BuildConfig = field(default_factory=BuildConfig)
    naive_rag: NaiveRAGConfig = field(default_factory=NaiveRAGConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    web: WebConfig = field(default_factory=WebConfig)

    # ── 便捷属性 ──────────────────────────────────────────

    @property
    def llm_model(self) -> str:
        """当前 LLM 模型名"""
        return self.models.llm

    @property
    def embedding_model(self) -> str:
        """当前 Embedding 模型名"""
        return self.models.embedding

    @property
    def embedding_dim(self) -> int:
        """Embedding 向量维度"""
        return self.models.embedding_dim

    @property
    def working_dir(self) -> str:
        """LightRAG 工作目录"""
        return self.lightrag.working_dir

    @property
    def papers_dir(self) -> str:
        return self.paths.papers_dir

    @property
    def processed_dir(self) -> str:
        return self.paths.processed_dir

    @property
    def graph_file(self) -> str:
        """知识图谱文件完整路径"""
        return os.path.join(self.working_dir, "graph_chunk_entity_relation.graphml")

    def print_summary(self):
        """打印当前配置摘要（启动时调用）"""
        print(f"  LLM 模型      : {self.llm_model}")
        print(f"  Embedding 模型: {self.embedding_model} ({self.embedding_dim}d)")
        print(f"  Ollama 并发   : {self.ollama.num_parallel}")
        print(f"  分块大小      : {self.build.max_chunk_chars} 字符")
        print(f"  块超时        : {self.build.timeout_seconds} 秒")
        print(f"  工作目录      : {self.working_dir}")


# ── 加载函数 ──────────────────────────────────────────────────

def _load_yaml_config(config_path: str) -> dict:
    """从 YAML 文件加载原始配置字典"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"配置文件不存在: {config_path}\n"
            f"请确保 config.yaml 在项目根目录"
        )
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _dict_to_app_config(raw: dict) -> AppConfig:
    """将 YAML 字典转换为 AppConfig 数据类"""
    return AppConfig(
        models=ModelConfig(**raw.get("models", {})),
        ollama=OllamaConfig(**raw.get("ollama", {})),
        lightrag=LightRAGConfig(**raw.get("lightrag", {})),
        build=BuildConfig(**raw.get("build", {})),
        naive_rag=NaiveRAGConfig(**raw.get("naive_rag", {})),
        paths=PathsConfig(**raw.get("paths", {})),
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
        web=WebConfig(**raw.get("web", {})),
    )


# ── 单例加载（模块级别，只加载一次）──────────────────────────

# 从项目根目录找到 config.yaml
# 优先使用环境变量 ACADEMICMIND_CONFIG，否则从调用方路径推导
def _find_config() -> str:
    env_config = os.environ.get("ACADEMICMIND_CONFIG")
    if env_config:
        return env_config

    # 常见位置搜索
    candidates = [
        Path(__file__).parent.parent / "config.yaml",   # src/../config.yaml
        Path.cwd() / "config.yaml",
        Path.home() / ".config" / "academicmind" / "config.yaml",
    ]
    for path in candidates:
        if path.exists():
            return str(path)

    return str(candidates[0])  # 返回默认位置，报错让调用方看到


_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """获取配置（单例，首次调用时加载）"""
    global _config
    if _config is None:
        config_path = _find_config()
        raw = _load_yaml_config(config_path)
        _config = _dict_to_app_config(raw)
    return _config


# ── 模块级快捷访问 ────────────────────────────────────────
# 用法: from src.config import config; config.llm_model
config = get_config()
