"""
统一配置加载模块

功能：从 config.yaml 读取所有配置项，提供类型化的访问接口。
所有模块通过此模块读取配置，不再硬编码。

用法：
    from academic_mind.config import config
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
    llm: str = "qwen2.5:32b"
    llm_fallback: str = "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"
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
    llm_judge_model: str = "modelscope.cn/Qwen/Qwen2.5-7B-Instruct-GGUF:latest"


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
        return self.models.llm

    @property
    def embedding_model(self) -> str:
        return self.models.embedding

    @property
    def embedding_dim(self) -> int:
        return self.models.embedding_dim

    @property
    def working_dir(self) -> str:
        return self.lightrag.working_dir

    @property
    def papers_dir(self) -> str:
        return self.paths.papers_dir

    @property
    def processed_dir(self) -> str:
        return self.paths.processed_dir

    @property
    def graph_file(self) -> str:
        return os.path.join(self.working_dir, "graph_chunk_entity_relation.graphml")

    def print_summary(self):
        """打印当前配置摘要"""
        print(f"  LLM 模型      : {self.llm_model}")
        print(f"  Embedding 模型: {self.embedding_model} ({self.embedding_dim}d)")
        print(f"  Ollama 并发   : {self.ollama.num_parallel}")
        print(f"  分块大小      : {self.build.max_chunk_chars} 字符")
        print(f"  块超时        : {self.build.timeout_seconds} 秒")
        print(f"  工作目录      : {self.working_dir}")


# ── 加载函数 ──────────────────────────────────────────────────

def _load_yaml_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"配置文件不存在: {config_path}\n"
            f"请确保 config.yaml 在项目根目录"
        )
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _dict_to_app_config(raw: dict) -> AppConfig:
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


# ── 配置路径解析 ──────────────────────────────────────────────

def _find_config() -> str:
    """查找 config.yaml，支持多种路径"""
    env_config = os.environ.get("ACADEMICMIND_CONFIG")
    if env_config:
        return env_config

    # 从包目录向上找到项目根目录的 config.yaml
    candidates = [
        Path(__file__).parent.parent / "config.yaml",   # academic_mind/../config.yaml
        Path.cwd() / "config.yaml",
        Path.home() / ".config" / "academicmind" / "config.yaml",
    ]
    for path in candidates:
        if path.exists():
            return str(path)

    return str(candidates[0])


# ── 单例加载 ──────────────────────────────────────────────────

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
config = get_config()
