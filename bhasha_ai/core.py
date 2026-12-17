import io
import json
import os
import re
from functools import lru_cache
from typing import List, Tuple, TypedDict, Optional, Any

import numpy as np
import ollama
from rank_bm25 import BM25Okapi
from langgraph.graph import StateGraph, START, END

CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError("Only PDF and TXT files are supported.")


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 140) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(". ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def embed_texts(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    vectors = np.array(response.embeddings, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _tokenize_for_bm25(text: str) -> List[str]:
    """Unicode-aware lightweight tokenizer for English and Indic scripts."""
    return re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)


def hybrid_retrieve(
    question: str,
    chunks: List[str],
    vectors: np.ndarray,
    top_k: int = 4,
    rrf_k: int = 60,
) -> List[Tuple[str, float]]:
    """Combine dense embeddings and BM25 rankings with Reciprocal Rank Fusion."""
    if not chunks or vectors is None or len(vectors) == 0:
        return []

    qvec = embed_texts([question])[0]
    dense_scores = vectors @ qvec
    dense_order = np.argsort(dense_scores)[::-1]

    tokenized_chunks = [_tokenize_for_bm25(chunk) for chunk in chunks]
    query_tokens = _tokenize_for_bm25(question)
    if query_tokens and any(tokenized_chunks):
        bm25 = BM25Okapi(tokenized_chunks)
        sparse_scores = bm25.get_scores(query_tokens)
        sparse_order = np.argsort(sparse_scores)[::-1]
    else:
        sparse_order = np.array([], dtype=int)

    fused_scores = {}
    for rank, idx in enumerate(dense_order, start=1):
        fused_scores[int(idx)] = fused_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(sparse_order, start=1):
        fused_scores[int(idx)] = fused_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [(chunks[idx], float(score)) for idx, score in ranked[:top_k]]


def retrieve(
    question: str,
    chunks: List[str],
    vectors: np.ndarray,
    top_k: int = 4,
) -> List[Tuple[str, float]]:
    """Backward-compatible retrieval entry point; now uses hybrid RRF."""
    return hybrid_retrieve(question, chunks, vectors, top_k)


# ---------- Cross-encoder reranking ----------
DEFAULT_RERANKER_MODEL = os.getenv(
    "BHASHA_RERANKER_MODEL",
    "BAAI/bge-reranker-v2-m3",
)


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    """Load once and cache the local multilingual cross-encoder."""
    try:
        import torch
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "Cross-encoder dependencies are missing. Run: "
            "python -m pip install sentence-transformers"
        ) from exc

    device = "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    try:
        return CrossEncoder(
            model_name,
            max_length=512,
            device=device,
            trust_remote_code=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load reranker '{model_name}'. Check your internet connection "
            "for the first model download, available disk space, and the model name. "
            f"Original error: {exc}"
        ) from exc


def rerank_hits(
    question: str,
    candidates: List[Tuple[str, float]],
    top_k: int = 4,
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> List[Tuple[str, float]]:
    """
    Re-score candidate passages jointly with the query using a cross-encoder.
    Returned scores are raw reranker scores, not probabilities.
    """
    if not candidates:
        return []

    cross_encoder = _load_cross_encoder(model_name)
    pairs = [(question, passage) for passage, _ in candidates]
    scores = cross_encoder.predict(
        pairs,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    scores = np.asarray(scores).reshape(-1)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [
        (candidate[0], float(score))
        for candidate, score in ranked[:top_k]
    ]


def retrieve_comparison(
    question: str,
    chunks: List[str],
    vectors: np.ndarray,
    top_k: int = 4,
    candidate_k: Optional[int] = None,
    model_name: str = DEFAULT_RERANKER_MODEL,
):
    """Return (hybrid baseline hits, cross-encoder reranked hits)."""
    candidate_k = candidate_k or max(top_k * 3, top_k)
    baseline_hits = hybrid_retrieve(question, chunks, vectors, top_k=top_k)
    candidates = hybrid_retrieve(question, chunks, vectors, top_k=candidate_k)
    reranked = rerank_hits(question, candidates, top_k=top_k, model_name=model_name)
    return baseline_hits, reranked


def _chat(prompt: str, model: str = CHAT_MODEL) -> str:
    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful multilingual assistant. Be concise. "
                    "Do not repeat sentences. Never invent document facts."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        options={
            "temperature": 0,
            "num_predict": 350,
            "repeat_penalty": 1.2,
            "repeat_last_n": 128,
        },
    )
    return response.message.content.strip()


def answer_question(question: str, hits: List[Tuple[str, float]], model: str = CHAT_MODEL) -> str:
    if not hits:
        return "I couldn't find relevant information in the uploaded document."
    evidence = "\n\n".join(
        f"[PASSAGE {i + 1} | ranking score {score:.4f}]\n{text}"
        for i, (text, score) in enumerate(hits)
    )
    prompt = f"""Answer the user's question using ONLY the supplied passages.
Answer in the same language as the question when possible.
Do not use outside knowledge or invent facts. If the passages do not contain
the answer, say that the uploaded document does not provide enough information.
Keep the answer concise and non-repetitive. Cite passage numbers for factual claims.

PASSAGES:
{evidence}

QUESTION:
{question}
"""
    return _chat(prompt, model)


def make_quiz(source: str, model: str = CHAT_MODEL) -> str:
    return _chat(
        "Create exactly 5 multiple-choice questions from this material. "
        "Give four options, the correct answer and a brief explanation. "
        "Use only facts in the material. Avoid duplicate questions.\n\n" + source[:12000],
        model,
    )


def summarize_text(source: str, model: str = CHAT_MODEL) -> str:
    return _chat(
        "Summarize this material with: core idea, key terms, a simple explanation, "
        "and five takeaways. Use only the supplied material. Avoid repetition.\n\n"
        + source[:14000],
        model,
    )


def evaluate_answer_pair(q1: str, a1: str, q2: str, a2: str, model: str = CHAT_MODEL) -> str:
    prompt = f"""Compare these answers to questions intended to ask the same underlying thing.
Judge meaning and factual consistency, not wording. Return PASS, PARTIAL or FAIL,
shared facts, omissions/contradictions, unsupported claims and one improvement.

Question A: {q1}
Answer A: {a1}

Question B: {q2}
Answer B: {a2}
"""
    return _chat(prompt, model)


# ---------- LangGraph agent ----------
class AgentState(TypedDict, total=False):
    question: str
    chunks: List[str]
    vectors: Any
    top_k: int
    model: str
    use_reranker: bool
    reranker_model: str
    intent: str
    hits: List[Tuple[str, float]]
    answer: str
    trace: List[str]


def _classify_node(state: AgentState) -> AgentState:
    prompt = f"""Classify the user's requested action. Return exactly one label:
qa = ask a question or explain something from the uploaded document
quiz = create/generate/test me with quiz questions
summary = summarize/overview/key points of the uploaded document

If uncertain, choose qa.
User request: {state['question']}
Label:"""
    raw = _chat(prompt, state.get("model", CHAT_MODEL)).lower()
    match = re.search(r"\b(qa|quiz|summary)\b", raw)
    intent = match.group(1) if match else "qa"
    return {"intent": intent, "trace": state.get("trace", []) + [f"Intent classifier → {intent}"]}


def _retrieve_node(state: AgentState) -> AgentState:
    question = state["question"]
    top_k = state.get("top_k", 4)
    candidates = hybrid_retrieve(
        question,
        state["chunks"],
        state["vectors"],
        top_k=max(top_k * 3, top_k) if state.get("use_reranker", True) else top_k,
    )

    trace = state.get("trace", []) + [
        f"Hybrid retrieval (dense + BM25 + RRF) → {len(candidates)} candidates"
    ]
    if state.get("use_reranker", True):
        hits = rerank_hits(
            question,
            candidates,
            top_k=top_k,
            model_name=state.get("reranker_model", DEFAULT_RERANKER_MODEL),
        )
        trace.append(
            f"Cross-encoder reranking → selected top {len(hits)} from {len(candidates)} candidates"
        )
    else:
        hits = candidates[:top_k]
        trace.append("Cross-encoder reranking → disabled; using hybrid RRF order")

    return {
        "hits": hits,
        "trace": trace,
    }


def _answer_node(state: AgentState) -> AgentState:
    answer = answer_question(
        state["question"], state.get("hits", []), state.get("model", CHAT_MODEL)
    )
    return {"answer": answer, "trace": state.get("trace", []) + ["Grounded answer generation"]}


def _quiz_node(state: AgentState) -> AgentState:
    source = "\n\n".join(state["chunks"])
    answer = make_quiz(source, state.get("model", CHAT_MODEL))
    return {"answer": answer, "trace": state.get("trace", []) + ["Quiz tool executed on indexed document"]}


def _summary_node(state: AgentState) -> AgentState:
    source = "\n\n".join(state["chunks"])
    answer = summarize_text(source, state.get("model", CHAT_MODEL))
    return {"answer": answer, "trace": state.get("trace", []) + ["Summarization tool executed on indexed document"]}


def _route_intent(state: AgentState) -> str:
    return state.get("intent", "qa")


def build_agent():
    graph = StateGraph(AgentState)
    graph.add_node("classify", _classify_node)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("answer", _answer_node)
    graph.add_node("quiz", _quiz_node)
    graph.add_node("summary", _summary_node)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        _route_intent,
        {"qa": "retrieve", "quiz": "quiz", "summary": "summary"},
    )
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    graph.add_edge("quiz", END)
    graph.add_edge("summary", END)
    return graph.compile()


_AGENT = None


def run_agent(
    question: str,
    chunks: List[str],
    vectors: np.ndarray,
    top_k: int = 4,
    model: str = CHAT_MODEL,
    use_reranker: bool = True,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
):
    """Run the LangGraph router and return (answer, execution_trace, retrieved_hits)."""
    global _AGENT
    if _AGENT is None:
        _AGENT = build_agent()
    result = _AGENT.invoke(
        {
            "question": question,
            "chunks": chunks,
            "vectors": vectors,
            "top_k": top_k,
            "model": model,
            "use_reranker": use_reranker,
            "reranker_model": reranker_model,
            "trace": [],
        }
    )
    return result.get("answer", ""), result.get("trace", []), result.get("hits", [])
