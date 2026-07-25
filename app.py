"""Enterprise RAG Knowledge Assistant 的 Streamlit 演示入口。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import streamlit as st

from config import Settings, settings
from utils.document_loader import SUPPORTED_EXTENSIONS, list_knowledge_files, load_documents
from utils.embedding import (
    build_vector_store,
    clear_vector_store,
    create_embeddings,
    get_vector_store_metadata,
    vector_store_compatibility,
)
from utils.rag_chain import ask_question, test_provider_connection
from utils.text_splitter import split_documents


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="企业知识库助手",
    page_icon="📚",
    layout="wide",
)
settings.ensure_directories()

QUESTION_SUGGESTIONS = {
    ":material/deployed_code: 服务器部署流程": "公司的服务器部署流程是什么？",
    ":material/security: 知识库安全要求": "知识库安全要求有哪些？",
    ":material/support_agent: API 故障排查": "大模型 API 调用失败时应如何排查？",
}


@dataclass(frozen=True)
class BuildSummary:
    """一次知识库构建的摘要信息。"""

    document_count: int
    chunk_count: int
    failed_files: list[str]


def initialize_session_state() -> None:
    """集中初始化每个浏览器会话独立的状态。"""
    defaults: dict[str, Any] = {
        "messages": [],
        # 空字符串表示继续使用 .env 中的 Key，不会把密钥回显到前端。
        "provider_api_key": "",
        "provider_base_url": settings.openai_base_url,
        "provider_model_name": settings.model_name,
        "provider_embedding_model": settings.embedding_model,
        "provider_top_k": min(max(settings.top_k, 1), 8),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def get_active_config() -> Settings:
    """返回当前会话生效的模型配置，不写入 .env 或磁盘。"""
    return settings.with_runtime_overrides(
        api_key=st.session_state["provider_api_key"],
        base_url=st.session_state["provider_base_url"],
        model_name=st.session_state["provider_model_name"],
        embedding_model=st.session_state["provider_embedding_model"],
        top_k=st.session_state["provider_top_k"],
    )


def reset_provider_config() -> None:
    """恢复 .env 中的默认连接配置，并清空会话内临时 Key。"""
    st.session_state["provider_api_key"] = ""
    st.session_state["provider_base_url"] = settings.openai_base_url
    st.session_state["provider_model_name"] = settings.model_name
    st.session_state["provider_embedding_model"] = settings.embedding_model
    st.session_state["provider_top_k"] = min(max(settings.top_k, 1), 8)


def clear_chat_history() -> None:
    """清除当前浏览器会话的对话记录。"""
    st.session_state["messages"] = []
    st.session_state.pop("question_suggestions", None)


def save_uploaded_files(uploaded_files: Iterable[Any]) -> list[str]:
    """保存上传文件到本地 knowledge 目录，并防止路径穿越。"""
    saved_files: list[str] = []
    for uploaded_file in uploaded_files:
        safe_name = Path(uploaded_file.name).name
        if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文件类型：{safe_name}")
        target_path = settings.knowledge_dir / safe_name
        target_path.write_bytes(uploaded_file.getbuffer())
        saved_files.append(safe_name)
        logger.info("已保存上传文档：%s", safe_name)
    return saved_files


def rebuild_knowledge_base(config: Settings) -> BuildSummary:
    """用 knowledge 目录中的全部文档重建本地向量库。"""
    files = list_knowledge_files(settings.knowledge_dir)
    if not files:
        raise ValueError("请先上传至少一个 PDF、TXT 或 Markdown 文档。")

    load_result = load_documents(files)
    chunks = split_documents(
        load_result.documents,
        settings.chunk_size,
        settings.chunk_overlap,
    )
    chunk_count = build_vector_store(
        chunks,
        create_embeddings(config),
        settings.vector_db_dir,
        config,
    )
    return BuildSummary(
        document_count=len(files),
        chunk_count=chunk_count,
        failed_files=load_result.failed_files,
    )


def user_facing_error(exc: Exception) -> str:
    """将常见的模型服务异常转换为可执行的排查建议。"""
    error_text = str(exc).lower()
    if "401" in error_text or "unauthorized" in error_text or "authentication" in error_text:
        return "认证失败：请检查 API Key 是否正确、是否有额度，以及 Base URL 是否属于该服务商。"
    if "404" in error_text or "not found" in error_text:
        return "接口或模型不存在：请检查 Base URL 是否包含正确路径，以及模型名称是否可用。"
    if "429" in error_text or "rate limit" in error_text:
        return "服务限流或余额不足：请稍后重试，并检查服务商额度与并发限制。"
    if "timeout" in error_text or "timed out" in error_text:
        return "请求超时：请检查网络、Base URL 可访问性，或在 .env 中增大 REQUEST_TIMEOUT。"
    if "embedding" in error_text:
        return "Embedding 调用失败：请确认服务商支持 /embeddings 接口，并填写对应的嵌入模型。"
    return "请求未完成：请检查模型服务配置与网络连接，详细信息已写入本地日志。"


def render_sources(sources: list[dict[str, Any]]) -> None:
    """展示可追溯的检索证据。"""
    if not sources:
        return

    with st.expander(
        f"查看参考来源（{len(sources)} 条）",
        icon=":material/format_quote:",
    ):
        for index, source in enumerate(sources, start=1):
            st.markdown(f"**{index}. {source['file_name']}** · 页码：{source['page']}")
            st.caption(f"向量距离：{source['distance']}（数值越小，语义越接近）")
            st.code(source["content"], language=None)


def show_chat_history() -> None:
    """在 Streamlit 重运行后恢复当前会话的消息与引用。"""
    for message in st.session_state["messages"]:
        avatar = ":material/person:" if message["role"] == "user" else ":material/smart_toy:"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))


def render_provider_settings() -> None:
    """渲染模型连接配置；用户输入的 Key 仅存在当前会话。"""
    with st.expander("模型连接", icon=":material/tune:"):
        st.caption("支持 OpenAI 兼容服务。Key 不会保存到 .env、日志或向量库。")
        with st.form("provider_settings", border=False):
            st.text_input(
                "API Key",
                type="password",
                key="provider_api_key",
                placeholder="留空则使用 .env 中的 OPENAI_API_KEY",
            )
            st.text_input(
                "Base URL",
                key="provider_base_url",
                help="例如：https://api.openai.com/v1。请填写服务商提供的完整兼容地址。",
            )
            st.text_input("对话模型", key="provider_model_name")
            st.text_input("Embedding 模型", key="provider_embedding_model")
            st.slider("检索片段数量（Top-K）", 1, 8, key="provider_top_k")
            apply_clicked = st.form_submit_button(
                "应用当前会话配置",
                icon=":material/save:",
                width="stretch",
            )
            test_clicked = st.form_submit_button(
                "测试 API 连接",
                icon=":material/network_check:",
                width="stretch",
            )

        config = get_active_config()
        if apply_clicked:
            issues = config.validate_model_config()
            if issues:
                st.error(f"配置未完成：{', '.join(issues)}", icon=":material/error:")
            else:
                st.toast("已应用会话配置", icon="✅")

        if test_clicked:
            issues = config.validate_model_config()
            if issues:
                st.error(f"请先完善配置：{', '.join(issues)}", icon=":material/error:")
            else:
                try:
                    with st.status("正在验证 Embedding 与对话模型…", expanded=True) as status:
                        status.write("测试 Embedding 接口")
                        response = test_provider_connection(config)
                        status.write("测试 Chat Completions 接口")
                        status.update("API 连接可用", state="complete", expanded=False)
                    st.success(f"连接成功，模型响应：{response[:80]}", icon=":material/check_circle:")
                except Exception as exc:
                    logger.exception("模型连接测试失败")
                    st.error(user_facing_error(exc), icon=":material/error:")

        st.button(
            "恢复 .env 默认配置",
            icon=":material/restart_alt:",
            on_click=reset_provider_config,
            width="stretch",
        )


def render_knowledge_controls(config: Settings) -> None:
    """渲染文档上传、构建和本地知识库状态。"""
    st.subheader("知识库", anchor=False)
    uploaded_files = st.file_uploader(
        "上传企业资料",
        type=[suffix.lstrip(".") for suffix in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        help="支持 PDF、TXT、Markdown。上传文件仅保存在当前电脑的 knowledge/ 目录。",
    )

    issues = config.validate_model_config()
    build_clicked = st.button(
        "构建或更新知识库",
        type="primary",
        icon=":material/database:",
        width="stretch",
        disabled=bool(issues),
    )
    if issues:
        st.caption("请先在“模型连接”中完成 API 配置，再构建向量库。")

    if build_clicked:
        try:
            with st.status("正在构建知识库…", expanded=True) as status:
                if uploaded_files:
                    saved_files = save_uploaded_files(uploaded_files)
                    status.write(f"已保存 {len(saved_files)} 个上传文件")
                status.write("正在解析文档与切片")
                summary = rebuild_knowledge_base(config)
                status.write("已生成向量并安全替换本地 FAISS 索引")
                status.update("知识库构建完成", state="complete", expanded=False)
            st.success(
                f"已处理 {summary.document_count} 个文档，写入 {summary.chunk_count} 个文本片段。",
                icon=":material/check_circle:",
            )
            if summary.failed_files:
                st.warning(
                    f"以下文件未能解析，其他文件已正常入库：{', '.join(summary.failed_files)}",
                    icon=":material/warning:",
                )
        except Exception as exc:
            logger.exception("知识库构建失败")
            st.error(user_facing_error(exc), icon=":material/error:")

    if st.button(
        "清空本地索引",
        icon=":material/delete_sweep:",
        width="stretch",
    ):
        clear_vector_store(settings.vector_db_dir)
        clear_chat_history()
        st.success("已清空向量索引和当前对话，原始文档仍保留在本地。")

    if st.button(
        "清空当前对话",
        icon=":material/chat_delete:",
        on_click=clear_chat_history,
        width="stretch",
    ):
        pass

    st.space("small")
    knowledge_files = list_knowledge_files(settings.knowledge_dir)
    metadata = get_vector_store_metadata(settings.vector_db_dir)
    is_ready, status_text = vector_store_compatibility(config, settings.vector_db_dir)
    with st.container(border=True):
        if is_ready:
            st.badge("知识库已就绪", icon=":material/check:", color="green")
        else:
            st.badge("需要构建", icon=":material/pending:", color="orange")
        st.caption(status_text)
        st.caption(f"本地文档：{len(knowledge_files)} 个")
        if metadata:
            st.caption(f"当前索引：{metadata.get('chunk_count', 0)} 个文本片段")
        if knowledge_files:
            with st.expander("查看本地文件", icon=":material/folder_open:"):
                for file_path in knowledge_files:
                    st.caption(f"• {file_path.name}")


def answer_question(question: str, config: Settings) -> None:
    """执行问答并将成功结果写入当前会话历史。"""
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        try:
            with st.status("正在检索知识库并生成回答…", expanded=True, type="compact") as status:
                status.write("检索相关文档片段")
                result = ask_question(question, config)
                status.write("基于检索证据生成回答")
                status.update("回答已生成", state="complete", expanded=False)
            st.markdown(result["answer"])
            render_sources(result["sources"])
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
            )
        except Exception as exc:
            logger.exception("问答失败")
            st.error(user_facing_error(exc), icon=":material/error:")


initialize_session_state()

st.title("企业知识库助手", anchor=False)
st.caption("本地 FAISS 检索 · LangChain RAG · OpenAI 兼容模型服务")

with st.sidebar:
    st.header("工作台", anchor=False)
    render_provider_settings()
    active_config = get_active_config()
    st.space("small")
    render_knowledge_controls(active_config)
    st.space("small")
    st.caption(f"对话模型：{active_config.model_name}")
    st.caption(f"Embedding 模型：{active_config.embedding_model}")

active_config = get_active_config()
knowledge_files = list_knowledge_files(settings.knowledge_dir)
metadata = get_vector_store_metadata(settings.vector_db_dir)
is_ready, status_text = vector_store_compatibility(active_config, settings.vector_db_dir)
config_is_valid = not active_config.validate_model_config()
chat_ready = config_is_valid and is_ready

document_metric, index_metric, retrieval_metric = st.columns(3)
document_metric.metric("本地文档", len(knowledge_files))
index_metric.metric("知识库状态", "已就绪" if is_ready else "待构建")
retrieval_metric.metric("检索 Top-K", active_config.top_k)

with st.container(border=True):
    if chat_ready:
        st.success("知识库已连接，可以开始提问。", icon=":material/check_circle:")
    elif not config_is_valid:
        st.info("请在左侧“模型连接”中填写第三方 API Key、Base URL 与模型名称。", icon=":material/key:")
    else:
        st.info(f"{status_text}。上传文档后点击“构建或更新知识库”。", icon=":material/database:")
    if metadata and metadata.get("built_at"):
        st.caption(f"索引最近构建时间：{metadata['built_at']}")

show_chat_history()

suggested_question: str | None = None
if not st.session_state["messages"]:
    st.subheader("从一个示例问题开始", anchor=False)
    selected_suggestion = st.pills(
        "示例问题",
        list(QUESTION_SUGGESTIONS),
        key="question_suggestions",
        label_visibility="collapsed",
        disabled=not chat_ready,
        width="stretch",
    )
    if selected_suggestion:
        suggested_question = QUESTION_SUGGESTIONS[selected_suggestion]

typed_question = st.chat_input(
    "例如：公司的服务器部署流程是什么？",
    key="chat_input",
    disabled=not chat_ready,
    submit_mode="disable",
)
question = typed_question or suggested_question
if question:
    answer_question(question, active_config)
