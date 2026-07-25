"""RAG 问答链：检索证据、构造 Prompt、调用大语言模型。"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import Settings
from utils.embedding import create_embeddings, load_vector_store


logger = logging.getLogger(__name__)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是企业知识库助手。请仅根据提供的参考资料回答问题。"
            "如果资料不足以支持结论，请明确回答“知识库中未找到足够依据”，"
            "不要补充猜测或外部知识。回答使用中文、准确且简洁。",
        ),
        (
            "human",
            "参考资料：\n{context}\n\n用户问题：\n{question}",
        ),
    ]
)


def _format_context(matches: list[tuple[Any, float]]) -> str:
    """为模型组织带有来源标识的上下文。"""
    context_blocks = []
    for index, (document, _) in enumerate(matches, start=1):
        source = document.metadata.get("source", "未知来源")
        page = document.metadata.get("page", "-")
        context_blocks.append(f"[资料 {index} | 文件：{source} | 页码：{page}]\n{document.page_content}")
    return "\n\n".join(context_blocks)


def ask_question(question: str, config: Settings, top_k: int | None = None) -> dict[str, Any]:
    """执行一次可追溯的 RAG 问答，返回答案和引用片段。"""
    question = question.strip()
    if not question:
        raise ValueError("请输入问题。")

    missing = config.validate_model_config()
    if missing:
        raise EnvironmentError(f"缺少环境变量：{', '.join(missing)}")

    k = top_k or config.top_k
    if k <= 0:
        raise ValueError("Top-K 必须大于 0。")

    embeddings = create_embeddings(config)
    vector_store = load_vector_store(embeddings, config.vector_db_dir)
    matches = vector_store.similarity_search_with_score(question, k=k)
    if not matches:
        return {"answer": "知识库中未找到足够依据。", "sources": []}

    llm = ChatOpenAI(
        model=config.model_name,
        api_key=config.openai_api_key,
        base_url=config.openai_base_url.rstrip("/"),
        temperature=0,
    )
    chain = RAG_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": _format_context(matches), "question": question})

    sources = [
        {
            "file_name": document.metadata.get("source", "未知来源"),
            "page": document.metadata.get("page", "-"),
            "content": document.page_content,
            # FAISS 的距离越小，表示向量语义越接近。
            "distance": round(float(distance), 4),
        }
        for document, distance in matches
    ]
    logger.info("问题回答完成：检索到 %s 条证据", len(sources))
    return {"answer": answer, "sources": sources}
