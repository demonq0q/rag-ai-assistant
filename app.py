"""Enterprise RAG Knowledge Assistant 的 Streamlit 演示入口。"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from config import settings
from utils.document_loader import SUPPORTED_EXTENSIONS, list_knowledge_files, load_documents
from utils.embedding import build_vector_store, clear_vector_store, create_embeddings
from utils.rag_chain import ask_question
from utils.text_splitter import split_documents


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="企业知识库智能问答", page_icon="📚", layout="wide")
settings.ensure_directories()


def save_uploaded_files(uploaded_files: list[st.runtime.uploaded_file_manager.UploadedFile]) -> int:
    """将上传文件保存到本地 knowledge 目录，使用文件名防止路径穿越。"""
    saved_count = 0
    for uploaded_file in uploaded_files:
        safe_name = Path(uploaded_file.name).name
        target_path = settings.knowledge_dir / safe_name
        target_path.write_bytes(uploaded_file.getbuffer())
        saved_count += 1
        logger.info("已保存上传文档：%s", safe_name)
    return saved_count


def rebuild_knowledge_base() -> int:
    """从 knowledge 目录的全部文档重新构建本地向量库。"""
    files = list_knowledge_files(settings.knowledge_dir)
    if not files:
        raise ValueError("请先上传至少一个 PDF、TXT 或 Markdown 文档。")

    raw_documents = load_documents(files)
    chunks = split_documents(raw_documents, settings.chunk_size, settings.chunk_overlap)
    embeddings = create_embeddings(settings)
    return build_vector_store(chunks, embeddings, settings.vector_db_dir)


def render_sources(sources: list[dict]) -> None:
    """展示可追溯的检索证据。"""
    if not sources:
        return
    with st.expander(f"参考来源（{len(sources)} 条）", expanded=False):
        for index, source in enumerate(sources, start=1):
            st.markdown(
                f"**{index}. {source['file_name']}** · 页码：{source['page']} · "
                f"向量距离：`{source['distance']}`（越小越相关）"
            )
            st.code(source["content"], language=None)


def show_chat_history() -> None:
    """在 Streamlit 重运行后恢复本轮会话展示。"""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))


if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("📚 企业知识库智能问答系统")
st.caption("Enterprise RAG Knowledge Assistant · 本地 FAISS 检索 + OpenAI 兼容大模型 API")

with st.sidebar:
    st.header("知识库管理")
    uploaded_files = st.file_uploader(
        "上传企业文档",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
        help="文件会保存到本地 knowledge/ 目录，并在构建时统一写入 FAISS。",
    )
    if st.button("构建知识库", type="primary", width="stretch"):
        missing = settings.validate_model_config()
        if missing:
            st.error(f"请先在 .env 中配置：{', '.join(missing)}")
        else:
            try:
                if uploaded_files:
                    save_uploaded_files(uploaded_files)
                with st.spinner("正在解析文档、生成向量并构建 FAISS 索引..."):
                    chunk_count = rebuild_knowledge_base()
                st.success(f"知识库构建成功，共写入 {chunk_count} 个文本切片。")
            except Exception as exc:
                logger.exception("知识库构建失败")
                st.error(f"知识库构建失败：{exc}")

    if st.button("清空向量库", width="stretch"):
        clear_vector_store(settings.vector_db_dir)
        st.session_state.messages = []
        st.success("已清空本地向量库，原始文档仍保留在 knowledge/ 目录。")

    st.divider()
    st.subheader("本地文档")
    knowledge_files = list_knowledge_files(settings.knowledge_dir)
    if knowledge_files:
        for file_path in knowledge_files:
            st.caption(f"• {file_path.name}")
    else:
        st.caption("尚未上传文档")

    st.divider()
    st.caption(f"Chat Model：{settings.model_name}")
    st.caption(f"Embedding Model：{settings.embedding_model}")

show_chat_history()

if question := st.chat_input("例如：公司的服务器部署流程是什么？"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("正在检索知识库并生成回答..."):
                result = ask_question(question, settings)
            st.markdown(result["answer"])
            render_sources(result["sources"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
            )
        except FileNotFoundError as exc:
            st.warning(str(exc))
        except Exception as exc:
            logger.exception("问答失败")
            st.error(f"问答失败：{exc}")
