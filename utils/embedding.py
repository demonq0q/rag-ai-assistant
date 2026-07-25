"""Embedding、FAISS 持久化与向量库兼容性校验。"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from config import Settings, normalize_base_url


logger = logging.getLogger(__name__)

METADATA_FILE_NAME = "rag_metadata.json"


class VectorStoreCompatibilityError(ValueError):
    """当前模型配置与已有向量索引不匹配。"""


def _ensure_vector_db_directory(vector_db_dir: Path) -> None:
    """创建索引目录并保留 Git 空目录占位文件。"""
    vector_db_dir.mkdir(parents=True, exist_ok=True)
    (vector_db_dir / ".gitkeep").touch(exist_ok=True)


def _metadata_path(vector_db_dir: Path) -> Path:
    return vector_db_dir / METADATA_FILE_NAME


def get_vector_store_metadata(vector_db_dir: Path) -> dict[str, Any] | None:
    """读取本地索引元数据；旧版或损坏索引返回 None。"""
    metadata_path = _metadata_path(vector_db_dir)
    if not metadata_path.exists():
        return None

    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("向量库元数据无法读取：%s", metadata_path)
        return None
    return data if isinstance(data, dict) else None


def _write_metadata(vector_db_dir: Path, config: Settings, chunk_count: int) -> None:
    """写入不含密钥的索引元数据，用于防止错误混用 Embedding。"""
    metadata = {
        "schema_version": 1,
        "embedding_model": config.embedding_model,
        "base_url": normalize_base_url(config.openai_base_url),
        "chunk_count": chunk_count,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    _metadata_path(vector_db_dir).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def create_embeddings(config: Settings) -> OpenAIEmbeddings:
    """创建兼容 OpenAI Embeddings 接口的客户端。

    关闭本地 tiktoken 长度预检查，以兼容第三方服务的自定义模型名称和分词器。
    """
    return OpenAIEmbeddings(
        model=config.embedding_model,
        api_key=config.openai_api_key,
        base_url=normalize_base_url(config.openai_base_url),
        request_timeout=config.request_timeout,
        max_retries=2,
        check_embedding_ctx_length=False,
    )


def build_vector_store(
    documents: list[Document],
    embeddings: OpenAIEmbeddings,
    vector_db_dir: Path,
    config: Settings,
) -> int:
    """构建 FAISS，并在成功后原子替换旧索引。

    Embedding API 调用失败时，会保留已有的可用索引，避免一次构建失败导致知识库丢失。
    """
    if not documents:
        raise ValueError("没有可写入向量库的文本切片。")

    temporary_dir = vector_db_dir.with_name(f"{vector_db_dir.name}.building")
    backup_dir = vector_db_dir.with_name(f"{vector_db_dir.name}.backup")
    for work_dir in (temporary_dir, backup_dir):
        if work_dir.exists():
            shutil.rmtree(work_dir)

    try:
        _ensure_vector_db_directory(temporary_dir)
        vector_store = FAISS.from_documents(documents, embeddings)
        vector_store.save_local(str(temporary_dir))
        _write_metadata(temporary_dir, config, len(documents))

        if vector_db_dir.exists():
            vector_db_dir.replace(backup_dir)
        try:
            temporary_dir.replace(vector_db_dir)
        except Exception:
            if backup_dir.exists() and not vector_db_dir.exists():
                backup_dir.replace(vector_db_dir)
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise

    logger.info("FAISS 向量库构建完成：%s 个切片，目录：%s", len(documents), vector_db_dir)
    return len(documents)


def vector_store_compatibility(
    config: Settings, vector_db_dir: Path
) -> tuple[bool, str]:
    """检查当前 Embedding 配置是否可安全查询已有索引。"""
    if not (vector_db_dir / "index.faiss").exists():
        return False, "尚未构建知识库"

    metadata = get_vector_store_metadata(vector_db_dir)
    if metadata is None:
        return False, "索引缺少模型元数据，请重新构建知识库"

    mismatches = []
    if metadata.get("embedding_model") != config.embedding_model:
        mismatches.append("Embedding 模型")
    if normalize_base_url(str(metadata.get("base_url", ""))) != normalize_base_url(
        config.openai_base_url
    ):
        mismatches.append("Embedding 服务地址")

    if mismatches:
        return False, f"{'、'.join(mismatches)}已变更，请重新构建知识库"
    return True, "知识库已就绪"


def load_vector_store(
    embeddings: OpenAIEmbeddings, vector_db_dir: Path, config: Settings
) -> FAISS:
    """加载当前应用生成且与 Embedding 配置匹配的本地 FAISS 索引。"""
    is_compatible, message = vector_store_compatibility(config, vector_db_dir)
    if not is_compatible:
        raise VectorStoreCompatibilityError(message)

    # FAISS 本地加载会反序列化元数据；仅加载本应用在本机生成的 vector_db。
    return FAISS.load_local(
        str(vector_db_dir), embeddings, allow_dangerous_deserialization=True
    )


def clear_vector_store(vector_db_dir: Path) -> None:
    """删除本项目生成的本地索引，保留原始文档以便重新构建。"""
    if vector_db_dir.exists():
        shutil.rmtree(vector_db_dir)
    _ensure_vector_db_directory(vector_db_dir)
    logger.info("已清空向量库：%s", vector_db_dir)
