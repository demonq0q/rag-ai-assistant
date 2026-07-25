"""企业文档加载模块，支持 PDF、TXT 与 Markdown。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


@dataclass(frozen=True)
class DocumentLoadResult:
    """文档解析结果；个别文件失败不会阻塞其他文件入库。"""

    documents: list[Document]
    failed_files: list[str]


def list_knowledge_files(knowledge_dir: Path) -> list[Path]:
    """列出知识库目录中受支持的文件。"""
    if not knowledge_dir.exists():
        return []
    return sorted(
        path
        for path in knowledge_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _load_text_file(file_path: Path) -> list[Document]:
    """读取常见中文文本编码，失败时抛出清晰异常。"""
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            content = file_path.read_text(encoding=encoding)
            return [Document(page_content=content, metadata={"source": file_path.name})]
        except UnicodeDecodeError as exc:
            last_error = exc

    raise ValueError(f"无法识别文件编码：{file_path.name}") from last_error


def load_documents(file_paths: Iterable[Path]) -> DocumentLoadResult:
    """加载文件并补充统一的来源元数据。

    单个文件解析失败会记录日志并继续处理其他文件，便于演示现场定位问题。
    """
    all_documents: list[Document] = []
    failed_files: list[str] = []

    for file_path in file_paths:
        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            logger.warning("跳过不支持的文件类型：%s", file_path.name)
            continue

        try:
            if suffix == ".pdf":
                documents = PyPDFLoader(str(file_path)).load()
            else:
                documents = _load_text_file(file_path)

            for document in documents:
                document.metadata["source"] = file_path.name
                document.metadata["file_type"] = suffix.lstrip(".")
                # PDF 保留页码；TXT 和 Markdown 使用 1 作为页面标识。
                document.metadata["page"] = document.metadata.get("page", 0) + 1

            all_documents.extend(documents)
            logger.info("文档加载成功：%s，共 %s 个文本单元", file_path.name, len(documents))
        except Exception as exc:  # 文档可能加密、损坏或编码异常。
            logger.exception("文档加载失败：%s", file_path.name)
            failed_files.append(file_path.name)
            continue

    if not all_documents:
        raise ValueError("未解析到有效文本，请检查上传的文件内容。")

    if failed_files:
        logger.warning("以下文件未能解析：%s", "；".join(failed_files))

    return DocumentLoadResult(documents=all_documents, failed_files=failed_files)
