"""Embedding 与本地 FAISS 向量库模块。"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from config import Settings


logger = logging.getLogger(__name__)


def _ensure_vector_db_directory(vector_db_dir: Path) -> None:
    """创建索引目录并保留 Git 空目录占位文件。"""
    vector_db_dir.mkdir(parents=True, exist_ok=True)
    (vector_db_dir / ".gitkeep").touch(exist_ok=True)


def create_embeddings(config: Settings) -> OpenAIEmbeddings:
    """创建兼容 OpenAI Embeddings 接口的客户端。"""
    return OpenAIEmbeddings(
        model=config.embedding_model,
        api_key=config.openai_api_key,
        base_url=config.openai_base_url.rstrip("/"),
    )


def build_vector_store(
    documents: list[Document], embeddings: OpenAIEmbeddings, vector_db_dir: Path
) -> int:
    """用全部本地文档重建 FAISS，避免重复上传导致重复向量。"""
    if not documents:
        raise ValueError("没有可写入向量库的文本切片。")

    if vector_db_dir.exists():
        shutil.rmtree(vector_db_dir)
    _ensure_vector_db_directory(vector_db_dir)

    vector_store = FAISS.from_documents(documents, embeddings)
    vector_store.save_local(str(vector_db_dir))
    logger.info("FAISS 向量库构建完成：%s 个切片，目录：%s", len(documents), vector_db_dir)
    return len(documents)


def load_vector_store(embeddings: OpenAIEmbeddings, vector_db_dir: Path) -> FAISS:
    """加载本应用生成的本地 FAISS 索引。

    FAISS 本地加载会反序列化元数据；仅加载由本应用在本机创建的 vector_db。
    """
    index_file = vector_db_dir / "index.faiss"
    if not index_file.exists():
        raise FileNotFoundError("尚未构建知识库，请先上传文档并点击“构建知识库”。")

    return FAISS.load_local(
        str(vector_db_dir), embeddings, allow_dangerous_deserialization=True
    )


def clear_vector_store(vector_db_dir: Path) -> None:
    """删除本项目生成的本地索引，保留原始文档以便重新构建。"""
    if vector_db_dir.exists():
        shutil.rmtree(vector_db_dir)
    _ensure_vector_db_directory(vector_db_dir)
    logger.info("已清空向量库：%s", vector_db_dir)
