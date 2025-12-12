import time
import requests
import pandas as pd

from langchain_community.document_loaders import PyPDFLoader
from src.rag_pipeline import build_rag
from src.rag_pipeline_graph import build_graph_rag

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral:7b-instruct-q4_K_M"

def call_ollama(prompt: str):
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }
    t0 = time.time()
    r = requests.post(OLLAMA_URL, json=payload, timeout=600)
    r.raise_for_status()
    dt = time.time() - t0
    data = r.json()

    # Ollama returns token counts in these fields (most builds):
    prompt_tokens = data.get("prompt_eval_count", None)
    output_tokens = data.get("eval_count", None)

    return {
        "response_time_s": dt,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "answer": data.get("response", "")
    }

def build_prompt(question: str, docs):
    context = "\n\n".join(
        [f"[Doc {i+1}] {d.page_content}" for i, d in enumerate(docs)]
    )
    return f"""You are a helpful assistant.
Answer using ONLY the context below.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

def get_retriever(chain):
    # RetrievalQA keeps retriever here in most versions:
    return chain.retriever

def run_benchmark(pdf_path: str, questions: list[str], k_docs: int = 5):
    base_chain = build_rag(pdf_path)
    graph_chain = build_graph_rag(pdf_path)

    base_ret = get_retriever(base_chain)
    graph_ret = get_retriever(graph_chain)

    rows = []
    for q in questions:
        # --- Baseline ---
        base_docs = base_ret.invoke(q)[:k_docs]
        base_prompt = build_prompt(q, base_docs)
        base_res = call_ollama(base_prompt)

        rows.append({
            "mode": "Baseline RAG",
            "question": q,
            "context_tokens": base_res["prompt_tokens"],
            "output_tokens": base_res["output_tokens"],
            "response_time_s": round(base_res["response_time_s"], 3),
        })

        # --- GraphRAG ---
        graph_docs = graph_ret.invoke(q)[:k_docs]
        graph_prompt = build_prompt(q, graph_docs)
        graph_res = call_ollama(graph_prompt)

        rows.append({
            "mode": "GraphRAG",
            "question": q,
            "context_tokens": graph_res["prompt_tokens"],
            "output_tokens": graph_res["output_tokens"],
            "response_time_s": round(graph_res["response_time_s"], 3),
        })

    df = pd.DataFrame(rows)
    df["tokens_per_s"] = (df["output_tokens"] / df["response_time_s"]).round(2)
    return df

if __name__ == "__main__":
    PDF_PATH = "C:/Users/ikram/Documents/ECE/mini_rag/data/mon_doc_.pdf"  
    QUESTIONS = [
        "What is the document about?",
        "List the main topics covered.",
        "Give a short summary of section 2.",
        "What is RAG?",
    ]

    df = run_benchmark(PDF_PATH, QUESTIONS, k_docs=5)
    print(df)

    print("\n--- Averages ---")
    print(df.groupby("mode")[["context_tokens", "output_tokens", "response_time_s", "tokens_per_s"]].mean().round(2))
