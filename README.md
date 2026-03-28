# FinSight — Intelligent Financial Research Assistant

> A production-grade AI system combining fine-tuned LLMs, agentic RAG, and LangGraph orchestration for intelligent financial analysis.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1.3-green)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Cloud-red)](https://qdrant.tech)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-teal)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## What is FinSight?

FinSight is an end-to-end financial research assistant that combines:

- **Fine-tuned Llama 3.2 3B** on 10,000 financial Q&A examples for domain expertise
- **Agentic RAG** using LangGraph that intelligently routes queries between financial documents and real-time web search
- **Qdrant vector database** for production-grade semantic search over earnings reports and SEC filings
- **Conversational memory** that maintains context across multi-turn financial discussions
- **FastAPI** serving the entire system as a production REST API

Unlike simple RAG chatbots, FinSight uses a LangGraph state machine that *decides* how to answer each question — whether to search internal documents, fetch live data from the web, or synthesize from both sources.

---

## Architecture

```
User Question
      │
      ▼
┌─────────────────────────────────────────────┐
│              LangGraph Agent                │
│                                             │
│  ┌──────────┐    ┌───────────────────────┐  │
│  │  Router  │───▶│  retrieve_documents   │  │
│  │  (LLM)   │    │  (Qdrant semantic     │  │
│  │          │    │   search)             │  │
│  │  Decides:│    └───────────┬───────────┘  │
│  │ documents│                │              │
│  │   or     │    ┌───────────▼───────────┐  │
│  │   web    │───▶│    search_web         │  │
│  └──────────┘    │  (DuckDuckGo)         │  │
│                  └───────────┬───────────┘  │
│                              │              │
│                  ┌───────────▼───────────┐  │
│                  │   generate_answer     │  │
│                  │   (LLM + chat history)│  │
│                  └───────────────────────┘  │
└─────────────────────────────────────────────┘
      │
      ▼
  Final Answer + Sources
```

---

## Key Features

### 1. Domain-Specific Fine-Tuning
- Base model: **Llama 3.2 3B Instruct** (Meta)
- Dataset: **gbharti/finance-alpaca** — 68,912 financial instruction-following examples
- Training: **QLoRA** (4-bit quantization, r=32, α=64) on Kaggle T4×2 GPUs
- Training time: ~5 hours on 10,000 samples
- Results: **ROUGE-1: 0.3304**, **ROUGE-L: 0.2379**

### 2. Agentic RAG with LangGraph
- **StateGraph** with typed state flowing through nodes
- **Conditional routing** — LLM decides at runtime whether to search documents or web
- **Memory** via `MemorySaver` with `thread_id` session management
- **Conversation history** using `HumanMessage`/`AIMessage` with `add_messages` reducer

### 3. Production Vector Database
- **Qdrant Cloud** (AWS eu-west-2) with 293 semantic chunks
- **multilingual-e5-large** embeddings (1024 dimensions)
- Cosine similarity search with k=5 retrieval
- Documents: Apple Q4 FY2024, Amazon Q3 2024, Microsoft Q4 2024, NVIDIA Q2 FY2025, Tesla Q3 2024

### 4. Intelligent Document Processing
- Automatic image-page filtering (Tesla PDF has many photo-only pages)
- `RecursiveCharacterTextSplitter` with 500 token chunks, 50 token overlap
- Source metadata preserved through retrieval pipeline
- Batched upload to Qdrant (50 chunks per batch) to handle cloud timeouts

### 5. Real-Time Web Search
- **DuckDuckGo** integration for live market data
- Automatically triggered for current stock prices, breaking news, latest earnings
- Seamlessly combined with document retrieval in the same conversation

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM Fine-tuning | Llama 3.2 3B + QLoRA (PEFT) |
| Training Framework | HuggingFace Transformers + TRL SFTTrainer |
| Agent Orchestration | LangGraph 1.1.3 |
| LLM Serving | Ollama (local inference) |
| Vector Database | Qdrant Cloud |
| Embeddings | intfloat/multilingual-e5-large |
| RAG Framework | LangChain |
| Web Search | DuckDuckGo (langchain-community) |
| API | FastAPI + Uvicorn |
| Containerization | Docker |
| Memory | LangGraph MemorySaver |
| PDF Processing | PyPDFLoader (LangChain) |

---

## Fine-Tuning Details

### Dataset
- **Source**: `gbharti/finance-alpaca` (Alpaca-format financial Q&A)
- **Size**: 10,000 samples (shuffled from 68,912 total)
- **Format**: Llama 3.2 chat template with system/user/assistant roles
- **Split**: 90% train / 10% validation

### Chat Format
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are FinSight, an expert financial assistant. Provide accurate,
detailed financial analysis and advice.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{instruction}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
{output}<|eot_id|>
```

### Training Configuration
```python
QLoRA:
  r = 32
  lora_alpha = 64
  lora_dropout = 0.1
  target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]

Training:
  epochs = 2
  batch_size = 1 (gradient_accumulation = 16, effective = 16)
  learning_rate = 2e-5
  lr_scheduler = cosine
  warmup_steps = 100
  optimizer = paged_adamw_8bit
  quantization = 4-bit NF4 double quantization
```

### Results
| Metric | Score |
|---|---|
| ROUGE-1 | 0.3304 |
| ROUGE-L | 0.2379 |
| Final Training Loss | 1.60 |
| GPU | Kaggle T4 × 2 |
| Training Time | ~5 hours |

---

## Project Structure

```
finsight/
├── notebooks/
│   └── finetune_llama.ipynb      # Kaggle fine-tuning notebook
├── data/
│   └── raw/                      # Financial PDFs (earnings reports)
│       ├── apple_q4_fy2024.pdf
│       ├── amazon_q3_2024.pdf
│       ├── microsoft_q4_2024.pdf
│       ├── nvidia_q2_fy2025.pdf
│       └── tesla_q3_2024.pdf
├── models/
│   └── finsight-llama/           # Fine-tuned LoRA adapter weights
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── chat_template.jinja
├── pipelines/
│   └── ingest.py                 # PDF → chunks → Qdrant pipeline
├── agent/
│   └── graph.py                  # LangGraph agentic RAG
├── api/
│   └── app.py                    # FastAPI REST endpoints
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Setup

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.ai) installed and running
- [Qdrant Cloud](https://cloud.qdrant.io) account (free tier works)

### 1. Clone and install

```bash
git clone https://github.com/omaradel227/finsight
cd finsight
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file:
```
QDRANT_URL=https://your-cluster.aws.cloud.qdrant.io
QDRANT_API_KEY=your-api-key
```

### 3. Pull Ollama model

```bash
ollama serve
ollama pull qwen2.5:3b
```

### 4. Ingest financial documents

Add PDF earnings reports to `data/raw/` then run:

```bash
python pipelines/ingest.py
```

This loads all PDFs, filters image-only pages, splits into 500-token chunks, embeds with `multilingual-e5-large`, and uploads 293 vectors to Qdrant in batches.

### 5. Run the agent

```bash
python agent/graph.py
```

### 6. Run the API

```bash
uvicorn api.app:api --host 0.0.0.0 --port 8000 --reload
```

---

## API Reference

### Health Check
```
GET /health
```
```json
{"status": "healthy", "service": "FinSight API"}
```

### Chat
```
POST /chat
```

**Request:**
```json
{
  "question": "What was Apple's total revenue in Q4 2024?",
  "thread_id": "user_123"
}
```

**Response:**
```json
{
  "question": "What was Apple's total revenue in Q4 2024?",
  "answer": "Apple reported total net sales of $94.93 billion for Q4 FY2024...",
  "sources": ["apple_q4_fy2024.pdf"],
  "thread_id": "user_123"
}
```

### Example Queries

```bash
# Document retrieval
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What was NVIDIA data center revenue in Q2 FY2025?", "thread_id": "u1"}'

# Web search (automatically triggered for live data)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Apple current stock price?", "thread_id": "u1"}'

# Follow-up using memory
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How does that compare to Amazon?", "thread_id": "u1"}'
```

---

## How the Agent Works

### Routing Logic

The router node uses an LLM to classify each question:

```
Documents → Apple, Amazon, Microsoft, NVIDIA, Tesla financials,
            earnings, revenue, profit, margins, balance sheet

Web      → Current stock prices, breaking news, macro data,
            companies not in document store
```

### Memory Architecture

Each conversation maintains state via `thread_id`:

```
Turn 1 — You: "What was NVIDIA's gross margin?"
         Bot: "NVIDIA's GAAP gross margin was 75.1% in Q2 FY2025..."

Turn 2 — You: "How does that compare to Apple?"
         Bot: "Comparing NVIDIA's 75.1% to Apple's 46.2%..."
              # "that" correctly resolved from conversation history
```

### Graph Flow

```
START → router → [documents] → retrieve_from_documents → generate_answer → END
               → [web]      → search_web               → generate_answer → END
```

---

## Docker

```bash
docker build -t finsight .
docker run -p 8000:8000 \
  -e QDRANT_URL=your-url \
  -e QDRANT_API_KEY=your-key \
  finsight
```

---

## Using the Fine-Tuned Model

The fine-tuned LoRA adapter is saved in `models/finsight-llama/`. To load it for direct inference:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)

model = PeftModel.from_pretrained(base_model, "models/finsight-llama")
tokenizer = AutoTokenizer.from_pretrained("models/finsight-llama")
```

The agent uses Ollama for faster local inference. The fine-tuned adapter can be swapped in by replacing the LLM initialization in `agent/graph.py`.

---

## Documents in Knowledge Base

| Company | Document | Period |
|---|---|---|
| Apple | Q4 FY2024 Consolidated Financial Statements | Sep 28, 2024 |
| Amazon | Q3 2024 Earnings Release | Sep 30, 2024 |
| Microsoft | Q4 2024 Results Analysis | Jun 30, 2024 |
| NVIDIA | Q2 FY2025 Financial Results | Jul 28, 2024 |
| Tesla | Q3 2024 Update (Form 8-K) | Sep 30, 2024 |

---

## Sample Conversation

```
You: What was Apple's total revenue in Q4 2024?
Source: [apple_q4_fy2024.pdf]
FinSight: Apple reported total net sales of $94.93 billion for Q4 FY2024,
          up 6% year-over-year. iPhone contributed $46.2B, Services $25.0B,
          Mac $7.7B, iPad $7.0B, and Wearables $9.0B.

You: Which company had the highest gross margin?
Source: [nvidia_q2_fy2025.pdf, apple_q4_fy2024.pdf]
FinSight: NVIDIA had the highest gross margin at 75.1% for Q2 FY2025,
          significantly ahead of Apple at 46.2% and Tesla at 19.8%.

You: What is Apple's current stock price?
Source: [Web Search]
FinSight: Apple (AAPL) is currently trading at $234.07...
```

---

## What I Learned Building This

- **QLoRA fine-tuning** on gated models requires HuggingFace authentication and careful dtype management — T4 GPUs require fp16, not bf16, which caused training instability that had to be debugged
- **LangGraph StateGraph** is fundamentally different from LangChain chains — state flows through nodes explicitly and conditional edges enable true agentic behavior rather than fixed pipelines
- **Qdrant Cloud** requires batched uploads for large vector sets to avoid timeout errors — uploading 293 chunks in batches of 50 was the fix
- **Conversation memory** in LangGraph uses the `add_messages` reducer to append rather than replace message history — a subtle but critical distinction from LangChain memory
- **Router accuracy** depends heavily on prompt engineering — the router needs explicit company names and financial terms to route correctly

---

## Author

**Omar Adel** — AI/ML Engineer

- GitHub: [omaradel227](https://github.com/omaradel227)
- LinkedIn: [omar-adel-252a19298](https://linkedin.com/in/omar-adel-252a19298)
- Email: o.gamalabbas@gmail.com