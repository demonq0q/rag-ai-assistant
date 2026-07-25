"""文本切片模块。"""

from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


logger = logging.getLogger(__name__)


def split_documents(
    documents: list[Document], chunk_size: int = 800, chunk_overlap: int = 120
) -> list[Document]:
    """按语义优先级切分文档，并保留来源元数据。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info("文本切片完成：原始单元 %s 个，切片 %s 个", len(documents), len(chunks))
    return chunks
