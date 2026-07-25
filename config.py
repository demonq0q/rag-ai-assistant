"""项目配置：读取 .env，并支持在 Streamlit 会话中临时覆盖模型连接。"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _read_int(name: str, default: int) -> int:
    """读取整数环境变量；配置格式错误时回退到安全默认值。"""
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def normalize_base_url(base_url: str) -> str:
    """规范化兼容 OpenAI 的 Base URL，不擅自补全供应商路径。"""
    return base_url.strip().rstrip("/")


@dataclass(frozen=True)
class Settings:
    """集中管理应用配置，避免在业务代码中散落环境变量。"""

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = normalize_base_url(
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    model_name: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    chunk_size: int = _read_int("CHUNK_SIZE", 800)
    chunk_overlap: int = _read_int("CHUNK_OVERLAP", 120)
    top_k: int = _read_int("TOP_K", 4)
    request_timeout: int = _read_int("REQUEST_TIMEOUT", 60)
    knowledge_dir: Path = BASE_DIR / "knowledge"
    vector_db_dir: Path = BASE_DIR / "vector_db"

    def ensure_directories(self) -> None:
        """确保首次运行时所需目录存在。"""
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)

    def with_runtime_overrides(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        embedding_model: str | None = None,
        top_k: int | None = None,
    ) -> "Settings":
        """返回只对当前 Streamlit 会话生效的配置副本。

        API Key 不会写入 .env、向量库元数据或日志；为空时继续使用 .env 配置。
        """
        return replace(
            self,
            openai_api_key=api_key.strip() if api_key else self.openai_api_key,
            openai_base_url=normalize_base_url(base_url)
            if base_url is not None
            else self.openai_base_url,
            model_name=model_name.strip() if model_name is not None else self.model_name,
            embedding_model=embedding_model.strip()
            if embedding_model is not None
            else self.embedding_model,
            top_k=top_k if top_k is not None else self.top_k,
        )

    def validate_model_config(self) -> list[str]:
        """返回缺失或格式不正确的模型配置项。"""
        issues = []
        if not self.openai_api_key:
            issues.append("OPENAI_API_KEY")

        parsed_url = urlparse(self.openai_base_url)
        if not self.openai_base_url or parsed_url.scheme not in {"http", "https"}:
            issues.append("OPENAI_BASE_URL（需以 http:// 或 https:// 开头）")
        if not self.model_name:
            issues.append("MODEL_NAME")
        if not self.embedding_model:
            issues.append("EMBEDDING_MODEL")
        if self.top_k <= 0:
            issues.append("TOP_K（必须大于 0）")
        return issues


settings = Settings()
