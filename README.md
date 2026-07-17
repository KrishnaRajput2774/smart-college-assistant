<![CDATA[<div align="center">

# 🎓 College Assistant — Conditional RAG Workflow

### An intelligent college chatbot powered by LangGraph conditional routing & RAG

[![Python](https://img.shields.io/badge/Python-3.14+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Workflow-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-F55036?style=for-the-badge&logo=meta&logoColor=white)](https://groq.com/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0467DF?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

**A smart college assistant that classifies student queries, routes them through conditional edges, retrieves context from official PDFs using RAG, and generates accurate answers — all orchestrated as a LangGraph state machine.**

[Getting Started](#-getting-started) · [How It Works](#-how-it-works) · [Architecture](#-architecture) · [Tech Stack](#-tech-stack)

</div>

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 **Intelligent Query Classification** | Automatically classifies queries into `academic`, `fee`, or `general` categories using LLM |
| 🔀 **Conditional Routing** | LangGraph conditional edges route queries to the appropriate RAG pipeline |
| 📄 **PDF-based RAG** | Retrieves answers from official college documents (Academics Handbook & Fee Structure) |
| 🎯 **Programme-Aware Responses** | Tailors answers based on the student's programme (BCA / BBA / B.Com Honours) |
| 💬 **Conversational Interface** | Interactive CLI chat with natural language understanding |
| ⚡ **Blazing Fast Inference** | Powered by Groq's Llama 3.3 70B for ultra-low-latency responses |

---

## 🏗 Architecture

The workflow is built as a **LangGraph state graph** with conditional routing:

```
┌─────────────────────────────────────────────────────────┐
│                     USER QUERY                          │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │   Classifier Node   │
              │  (LLM categorizes)  │
              └──────────┬──────────┘
                         │
            ┌────────────┼────────────┐
            │            │            │
            ▼            ▼            ▼
   ┌────────────┐ ┌────────────┐ ┌────────────┐
   │  Academic   │ │    Fee     │ │  General   │
   │  RAG Node   │ │  RAG Node  │ │   Node     │
   │ (PDF search)│ │(PDF search)│ │(LLM only)  │
   └──────┬─────┘ └──────┬─────┘ └──────┬─────┘
          │              │              │
          └──────────────┼──────────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │   Response Node     │
              │ (Generate answer)   │
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │      AI REPLY       │
              └─────────────────────┘
```

### 🔄 Workflow Breakdown

1. **Classifier Node** — The LLM reads the user query and assigns a category: `academic`, `fee`, or `general`
2. **Router** — A conditional edge inspects the `query_type` state and routes to the correct RAG node
3. **RAG Nodes** — `academic` and `fee` queries trigger PDF retrieval via FAISS; `general` queries skip retrieval
4. **Response Node** — The LLM generates a programme-aware answer using the retrieved context (or general knowledge)

---

## 🛠 Tech Stack

| Technology | Purpose |
|---|---|
| [LangGraph](https://langchain-ai.github.io/langgraph/) | State graph orchestration with conditional routing |
| [Groq](https://groq.com/) + Llama 3.3 70B | Ultra-fast LLM inference for classification & response generation |
| [FAISS](https://github.com/facebookresearch/faiss) | Local vector similarity search over PDF chunks |
| [HuggingFace Embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `all-MiniLM-L6-v2` for document embeddings |
| [LangChain Community](https://python.langchain.com/) | PDF loading, text splitting, retriever abstractions |
| [PyPDF](https://pypdf.readthedocs.io/) | PDF document parsing |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.14+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) or pip
- A **[Groq API Key](https://console.groq.com/keys)** (free tier available)

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/<your-username>/langgraph-college-assistant.git
cd langgraph-college-assistant
```

### 2️⃣ Set Up Environment Variables

```bash
cp .env.example .env
```

Open `.env` and fill in your API keys:

```env
GROQ_API_KEY="gsk_your_actual_key_here"
GOOGLE_API_KEY="your_google_key_here"      # optional
OPENAI_API_KEY="your_openai_key_here"      # optional
```

### 3️⃣ Install Dependencies

**Using uv (recommended):**
```bash
uv sync
```

**Using pip:**
```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Assistant

```bash
python conditional_workflow_RAG.py
```

---

## 💬 Usage

Once running, the assistant will prompt you to select your programme:

```
Welcome to the College Assistant

Which programme are you in?
1. BCA
2. BBA
3. B.Com (H)

Enter 1, 2 or 3: 1

Great! You're set as a BCA student.
```

Then start chatting:

```
You:  What is the minimum attendance required?
Assistant: According to the academics handbook, a minimum of 75% attendance
           is required in each course...

You:  What is the tuition fee for BCA?
Assistant: Based on the fee structure document, the tuition fee for BCA is...

You:  Hello! How are you?
Assistant: Hey there! I'm doing great, thanks for asking! How can I help
           you today with your BCA programme?

You:  exit
```

---

## 📂 Project Structure

```
langgraph-college-assistant/
├── conditional_workflow_RAG.py   # 🧠 Core workflow — graph, nodes, routing, CLI
├── main.py                       # 📌 Default entry point (placeholder)
├── academics_handbook.pdf        # 📄 College academics rules document
├── fee_structure.pdf             # 📄 College fee structure document
├── .env.example                  # 🔑 Environment variable template
├── .env                          # 🔒 Your actual API keys (git-ignored)
├── .gitignore                    # 🚫 Git ignore rules
├── pyproject.toml                # 📦 Project metadata & dependencies
├── requirements.txt              # 📦 Pip-compatible dependency list
├── uv.lock                       # 🔒 Lockfile for reproducible installs
└── README.md                     # 📖 You are here!
```

---

## 📚 How the RAG Pipeline Works

```mermaid
flowchart LR
    A["📄 PDF Document"] --> B["📝 Text Splitter<br/>(800 chars, 100 overlap)"]
    B --> C["🔢 HuggingFace Embeddings<br/>(all-MiniLM-L6-v2)"]
    C --> D["🗄️ FAISS Vector Store"]
    D --> E["🔍 Retriever (top-4 chunks)"]
    E --> F["🤖 LLM generates answer"]
```

1. **Load** — PDFs are loaded using `PyPDFLoader`
2. **Split** — Documents are chunked with `RecursiveCharacterTextSplitter` (800 chars, 100 overlap)
3. **Embed** — Chunks are embedded using HuggingFace's `all-MiniLM-L6-v2` model
4. **Store** — Vectors are indexed in a local FAISS vector store
5. **Retrieve** — Top 4 most relevant chunks are retrieved for each query
6. **Generate** — Groq's Llama 3.3 70B generates the final answer using retrieved context

---

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. 🍴 Fork the repository
2. 🌿 Create a feature branch (`git checkout -b feature/amazing-feature`)
3. 💾 Commit your changes (`git commit -m 'Add amazing feature'`)
4. 📤 Push to the branch (`git push origin feature/amazing-feature`)
5. 🔃 Open a Pull Request

---

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

---

<div align="center">

**Built with ❤️ using LangGraph & Groq**

⭐ Star this repo if you find it helpful!

</div>
]]>
