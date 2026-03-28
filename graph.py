from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, AIMessage
from langchain_ollama import OllamaLLM
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from qdrant_client import QdrantClient
from dotenv import load_dotenv
from typing import TypedDict, List, Annotated
import os


load_dotenv()

COLLECTION_NAME = "finsight"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
OLLAMA_MODEL = "qwen2.5:3b"

class State(TypedDict):
    question: str
    search_type: str
    context: str
    answer: str
    sources: List[str]
    chat_history: Annotated[List, add_messages]

llm = OllamaLLM(model=OLLAMA_MODEL, temperature=0.1)

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    timeout=60
)

vectorstore = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings,
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5},
)

search_tool = DuckDuckGoSearchRun()

def router(state: State) -> State:
    question = state["question"]
    history = state.get("chat_history", [])
    history_text = "\n".join([
        f"Human: {m.content}" if isinstance(m, HumanMessage)
        else f"AI: {m.content}"
        for m in history
    ])

    decision = llm.invoke(f"""You are a router for a financial research assistant.
Decide whether to search financial documents or the web.

If the question is about Apple, Amazon, Microsoft, NVIDIA, or Tesla financials, earnings, revenue, profit, margins → return "documents"
If the question is a follow-up referencing a previous financial question → return "documents"  
If the question is about current stock prices, latest news, or general knowledge → return "web"

Return ONLY one word: "documents" or "web"

Previous conversation:
{history_text}

Question: {question}
""")

    search_type = "documents" if "documents" in decision.lower() else "web"
    return {"search_type": search_type}


def retrieve_from_documents(state: State) -> State:
    question = state["question"]
    docs = retriever.invoke(question)
    
    context_parts = []
    sources = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        sources.append(source)
        context_parts.append(f"[Source {i+1}: {source}]\n{doc.page_content}")
    
    context = "\n\n---\n\n".join(context_parts)
    return {"context": context, "sources": list(set(sources))}


def search_web(state: State) -> State:
    question = state["question"]
    results = search_tool.run(question)
    return {"context": results, "sources": ["Web Search"]}


def generate_answer(state: State) -> State:
    question = state["question"]
    context = state["context"]
    sources = state.get("sources", [])
    history = state.get("chat_history", [])

    history_text = "\n".join([
        f"Human: {m.content}" if isinstance(m, HumanMessage)
        else f"AI: {m.content}"
        for m in history[-6:]  # last 3 turns
    ])

    prompt = f"""You are FinSight, an expert financial research assistant.
Use the context below to answer the question accurately and concisely.
If the context doesn't contain enough information, say so clearly.

Previous conversation:
{history_text}

Context:
{context}

Question: {question}

Answer:"""

    answer = llm.invoke(prompt)

    return {
        "answer": answer,
        "chat_history": [
            HumanMessage(content=question),
            AIMessage(content=answer)
        ]
    }


def route_decision(state: State) -> str:
    return state["search_type"]


graph = StateGraph(State)

graph.add_node("router", router)
graph.add_node("retrieve_from_documents", retrieve_from_documents)
graph.add_node("search_web", search_web)
graph.add_node("generate_answer", generate_answer)

graph.set_entry_point("router")

graph.add_conditional_edges(
    "router",
    route_decision,
    {
        "documents": "retrieve_from_documents",
        "web": "search_web"
    }
)

graph.add_edge("retrieve_from_documents", "generate_answer")
graph.add_edge("search_web", "generate_answer")
graph.add_edge("generate_answer", END)

memory = MemorySaver()
app = graph.compile(checkpointer=memory)


def run_agent():
    print("FinSight Financial Research Assistant")
    print("=" * 40)

    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question.lower() == "exit":
            break

        result = app.invoke(
            {"question": question},
            config={"configurable": {"thread_id": "user_123"}}
        )

        print(f"\nSource: {result['sources']}")
        print(f"\nFinSight: {result['answer']}")


if __name__ == "__main__":
    run_agent()