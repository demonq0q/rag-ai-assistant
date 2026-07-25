"""项目配置：从 .env 读取模型与本地路径配置。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """集中管理应用配置，避免在业务代码中散落环境变量。"""

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model_name: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    knowledge_dir: Path = BASE_DIR / "knowledge"
    vector_db_dir: Path = BASE_DIR / "vector_db"

    def ensure_directories(self) -> None:
        """确保首次运行时所需目录存在。"""
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)

    def validate_model_config(self) -> list[str]:
        """返回缺失的必要模型配置项。"""
        missing = []
        if not self.openai_api_key:
            missing.append("OPENAI_API_KEY")
        if not self.openai_base_url:
            missing.append("OPENAI_BASE_URL")
        if not self.model_name:
            missing.append("MODEL_NAME")
        if not self.embedding_model:
            missing.append("EMBEDDING_MODEL")
        return missing


settings = Settings()
