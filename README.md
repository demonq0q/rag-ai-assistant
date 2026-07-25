# 企业知识库智能问答系统

> Enterprise RAG Knowledge Assistant · 本地 FAISS 检索 + OpenAI 兼容大模型 API

一个可本地运行的企业知识库问答 Demo。系统支持上传 PDF、TXT、Markdown 文档，通过 RAG（检索增强生成）从本地 FAISS 向量库中检索相关内容，再调用大语言模型生成答案，并展示可追溯的引用来源。

## 功能特性

- 支持 PDF、TXT、Markdown 文档上传与解析
- 使用递归文本切片，将非结构化文档转换为可检索片段
- 调用兼容 OpenAI Embeddings API 的模型进行向量化
- 使用 FAISS 在本地保存并检索向量索引
- 基于 LangChain LCEL 构造 RAG 问答链
- 问答结果展示来源文件、页码、原始片段和向量距离
- 通过 `.env` 配置 API Key、Base URL、对话模型与嵌入模型
- 包含异常提示与日志，适合面试现场演示和故障排查

## 架构

```mermaid
flowchart LR
    A[上传 PDF / TXT / Markdown] --> B[文档解析]
    B --> C[文本切片]
    C --> D[Embedding API]
    D --> E[本地 FAISS 向量库]
    F[用户问题] --> G[问题向量化]
    G --> H[相似度检索 Top-K]
    E --> H
    H --> I[Prompt: 问题 + 检索上下文]
    I --> J[OpenAI 兼容 LLM API]
    J --> K[回答 + 引用来源]
```

## 项目结构

```text
rag-ai-assistant/
├── app.py                     # Streamlit 页面与交互入口
├── config.py                  # 环境变量与本地路径配置
├── requirements.txt           # Python 依赖
├── .env.example               # 环境变量示例（不含真实密钥）
├── .gitignore
├── knowledge/
│   └── 企业AI部署规范示例.md     # 可直接用于演示的样例知识文档
├── vector_db/                 # 运行时生成的本地 FAISS 索引（不提交）
└── utils/
    ├── document_loader.py     # 文档加载与解析
    ├── text_splitter.py       # 文本切片
    ├── embedding.py           # Embedding 与 FAISS 持久化
    └── rag_chain.py           # 检索、Prompt 与模型调用
```

## 环境要求

- Windows 10/11
- Python 3.11+
- 网络可访问所选模型服务
- 一个同时支持 `/chat/completions` 和 `/embeddings` 的 OpenAI 兼容 API 服务

本项目不需要 GPU，也不进行模型训练。

## 快速开始

### 1. 创建虚拟环境并安装依赖

在项目根目录打开 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 配置模型服务

复制配置模板：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`，以 OpenAI 为例：

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
MODEL_NAME=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

CHUNK_SIZE=800
CHUNK_OVERLAP=120
TOP_K=4
REQUEST_TIMEOUT=60
```

> `MODEL_NAME` 与 `EMBEDDING_MODEL` 通常不同。更换 DeepSeek、Qwen 或兼容网关时，请按供应商文档分别填写它支持的对话模型和嵌入模型。原生 Anthropic API 不是 OpenAI 兼容接口，需通过兼容网关或改用专用客户端。

也可以启动应用后，在左侧“模型连接”中临时填写第三方 API Key、Base URL、对话模型和 Embedding 模型。该配置只在当前浏览器会话中生效，API Key 不会写入 `.env`、日志或向量库。

### 3. 启动应用

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

浏览器访问 [http://localhost:8501](http://localhost:8501)。

## 演示流程

1. 启动后，左侧会显示内置样例文档 `企业AI部署规范示例.md`。
2. 点击“构建知识库”，系统完成解析、切片、Embedding 和 FAISS 本地保存。
3. 输入问题：`公司的服务器部署流程是什么？`
4. 查看模型回答，并展开“参考来源”，展示文件名、页码、命中文本和向量距离。
5. 上传自己的 PDF、TXT 或 Markdown 后，再点击“构建知识库”即可重新构建索引。

切换 Embedding 模型或服务地址后，应用会要求重新构建知识库，避免不同向量维度或模型空间混用。

## 实现说明

### 文档处理

- PDF：使用 `PyPDFLoader` 解析，保留页码元数据。
- TXT / Markdown：支持 UTF-8、UTF-8 BOM、GB18030 等常见中文编码。
- 文本切片：使用 `RecursiveCharacterTextSplitter`，默认切片长度为 800、重叠长度为 120。

### 检索与生成

1. 文档切片调用 Embedding API 转换为向量，并写入本地 FAISS。
2. 用户问题向量化后，按语义距离检索 Top-K 相关片段。
3. 将问题和检索片段构造成 Prompt。
4. 模型仅依据检索到的资料回答；证据不足时回复“知识库中未找到足够依据”。
5. 前端同时展示来源，便于核验答案。

## 常见问题

### `ModuleNotFoundError`

请确认命令使用了项目虚拟环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 构建知识库时报 401、404 或模型错误

依次检查：

1. `OPENAI_API_KEY` 是否正确且具备可用额度。
2. `OPENAI_BASE_URL` 是否包含供应商要求的版本路径（常见为 `/v1`）。
3. `MODEL_NAME` 是否是可用的对话模型。
4. `EMBEDDING_MODEL` 是否是该服务支持的嵌入模型。
5. 该服务是否同时提供 Chat Completions 和 Embeddings 两类接口。

### FAISS 加载安全提示

应用仅加载由当前程序在本机生成的 `vector_db/`。请不要替换为来源不明的 FAISS 索引文件，因为索引元数据需要反序列化。

## 安全说明

- `.env` 已被 `.gitignore` 忽略，禁止提交真实 API Key。
- `knowledge/` 默认只提交演示样例；企业真实文档与 `vector_db/` 索引均不会提交。
- 实际生产环境还应补充身份认证、角色权限、文档访问控制、审计日志和敏感信息脱敏。

## 后续可扩展方向

- 增加文档哈希与增量索引，减少重复 Embedding 成本。
- 引入 Reranker 提升召回排序质量。
- 增加会话历史、多轮问答与用户权限控制。
- 使用 Docker 容器化部署，并接入 Nginx、日志与监控平台。

## License

本项目用于学习、求职展示和企业 RAG 应用原型验证。
