import streamlit as st
import json
import os
import pandas as pd
from bhasha_ai.core import (
    extract_text,
    chunk_text,
    embed_texts,
    retrieve,
    answer_question,
    make_quiz,
    summarize_text,
    evaluate_answer_pair,
    run_agent,
    DEFAULT_RERANKER_MODEL,
)

st.set_page_config(
    page_title="BhashaAI | Learn without language barriers",
    page_icon="🌏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual system ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #0b1020;
        --panel: #111a2e;
        --panel2: #16223a;
        --line: rgba(148,163,184,.16);
        --text: #edf3ff;
        --muted: #9aabc4;
        --mint: #53e0c0;
        --blue: #7aa7ff;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(ellipse at 15% 0%, rgba(61,112,202,.18), transparent 38%),
          radial-gradient(ellipse at 90% 12%, rgba(54,205,174,.10), transparent 30%),
          var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(11,16,32,.75); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a2e 0%, #0e1729 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: var(--text); }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; letter-spacing: -.035em; }
    .hero {
        padding: 30px 34px;
        border: 1px solid rgba(122,167,255,.25);
        border-radius: 24px;
        background: linear-gradient(115deg, rgba(26,47,82,.96), rgba(17,42,58,.90));
        box-shadow: 0 18px 60px rgba(0,0,0,.22);
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: "Aa";
        position: absolute;
        right: 38px;
        top: -28px;
        font: 800 150px 'Manrope', sans-serif;
        color: rgba(83,224,192,.08);
        transform: rotate(-9deg);
    }
    .eyebrow {
        color: var(--mint);
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: .72rem;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .hero-title { font: 800 2.45rem 'Manrope', sans-serif; color: #f4f8ff; margin: 0; }
    .hero-copy { color: #b7c8df; font-size: 1.02rem; margin-top: 9px; max-width: 720px; }
    .pill {
        display: inline-block; padding: 6px 11px; margin: 14px 7px 0 0;
        border-radius: 999px; border: 1px solid rgba(83,224,192,.25);
        background: rgba(83,224,192,.08); color: #a8f4e2; font-size: .78rem;
    }
    .section-label {
        color: var(--muted); text-transform: uppercase; letter-spacing: .13em;
        font-size: .72rem; font-weight: 700; margin: 8px 0 12px;
    }
    .metric-card {
        background: linear-gradient(145deg, rgba(22,34,58,.96), rgba(17,26,46,.96));
        border: 1px solid var(--line); border-radius: 17px; padding: 17px 19px;
        min-height: 104px;
    }
    .metric-label { color: var(--muted); font-size: .78rem; }
    .metric-value { color: #f4f8ff; font: 800 1.45rem 'Manrope', sans-serif; margin-top: 5px; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; background: rgba(17,26,46,.8); padding: 7px;
        border: 1px solid var(--line); border-radius: 15px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px; color: #b7c8df; padding: 9px 17px; height: auto;
    }
    .stTabs [aria-selected="true"] {
        background: #203756 !important; color: #ffffff !important;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 11px; border: 1px solid rgba(83,224,192,.35);
        background: linear-gradient(100deg, #1e8f83, #2874a8);
        color: white; font-weight: 700; padding: .58rem 1rem;
        transition: transform .15s ease, filter .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        filter: brightness(1.12); transform: translateY(-1px); color: white;
    }
    div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea {
        background: #111d32; border: 1px solid var(--line); border-radius: 11px; color: white;
    }
    div[data-testid="stFileUploader"] {
        background: rgba(22,34,58,.55); border: 1px dashed rgba(122,167,255,.4);
        border-radius: 15px; padding: 10px;
    }
    .info-card {
        background: rgba(22,34,58,.72); border: 1px solid var(--line);
        border-radius: 16px; padding: 17px 19px; margin: 8px 0 14px;
    }
    .info-card strong { color: #eaf2ff; }
    .small-muted { color: var(--muted); font-size: .86rem; }
    [data-testid="stChatMessage"] {
        background: rgba(22,34,58,.48); border: 1px solid var(--line);
        border-radius: 16px; padding: 12px 15px; margin-bottom: 10px;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--line); border-radius: 13px; background: rgba(17,26,46,.6);
    }
    hr { border-color: var(--line); }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- State ----------
for key, default in {
    "chunks": [],
    "vectors": None,
    "history": [],
    "document_name": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🌏 BhashaAI")
    st.caption("LOCAL • PRIVATE • MULTILINGUAL")
    st.markdown("---")

    model = st.text_input("Local chat model", value="llama3.2:3b", help="Must match a model shown by `ollama list`.")
    top_k = st.slider("Final passages to use", min_value=2, max_value=6, value=4)
    use_reranker = st.checkbox(
        "Enable cross-encoder reranking",
        value=True,
        help="Ranks a larger hybrid-retrieval candidate set before selecting the final passages. The first run downloads the model."
    )
    reranker_model = st.text_input(
        "Reranker model",
        value=DEFAULT_RERANKER_MODEL,
        help="Default is a multilingual BGE reranker. First use requires an internet connection and disk space."
    )
    if use_reranker:
        st.caption("First reranker run may take several minutes while the model downloads.")

    st.markdown("### Your knowledge base")
    uploaded = st.file_uploader("Add a PDF or TXT", type=["pdf", "txt"], label_visibility="collapsed")

    if uploaded:
        st.caption(f"Selected: **{uploaded.name}**")
        if st.button("⚡ Index this document", use_container_width=True):
            try:
                with st.spinner("Reading, chunking and embedding your document locally..."):
                    raw = extract_text(uploaded)
                    new_chunks = chunk_text(raw)
                    if not new_chunks:
                        st.error("No readable text found. This may be a scanned PDF.")
                    else:
                        new_vectors = embed_texts(new_chunks)
                        st.session_state.chunks = new_chunks
                        st.session_state.vectors = new_vectors
                        st.session_state.history = []
                        st.session_state.document_name = uploaded.name
                        st.success(f"Indexed {len(new_chunks)} passages.")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    if st.session_state.chunks:
        st.markdown(
            f"""
            <div class="info-card">
              <div class="small-muted">ACTIVE DOCUMENT</div>
              <strong>📄 {st.session_state.document_name or "Knowledge base"}</strong><br>
              <span class="small-muted">{len(st.session_state.chunks)} passages indexed</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Clear knowledge base", use_container_width=True):
            st.session_state.chunks = []
            st.session_state.vectors = None
            st.session_state.history = []
            st.session_state.document_name = None
            st.rerun()

    st.markdown("---")
    st.markdown(
        '<div class="small-muted">Inference and embeddings run through your local Ollama service. '
        'No OpenAI API key is needed.</div>',
        unsafe_allow_html=True,
    )

# ---------- Hero ----------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Your knowledge. Every language.</div>
      <div class="hero-title">Learn beyond language barriers.</div>
      <div class="hero-copy">
        Ask questions about your documents in English, Hindi, Hinglish or Malayalam.
        BhashaAI retrieves supporting passages and answers from your material.
      </div>
      <span class="pill">● Local AI</span>
      <span class="pill">⌁ Retrieval augmented generation</span>
      <span class="pill">文 Multilingual</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Status metrics ----------
m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">KNOWLEDGE BASE</div>'
        f'<div class="metric-value">{"Ready" if st.session_state.chunks else "Not indexed"}</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">PASSAGES</div>'
        f'<div class="metric-value">{len(st.session_state.chunks)}</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">LOCAL MODEL</div>'
        f'<div class="metric-value" style="font-size:1.1rem">{model}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")
chat_tab, tools_tab, eval_tab, benchmark_tab = st.tabs(
    ["💬  Ask BhashaAI", "🧰  Learning studio", "🧪  Consistency lab", "📊  Evaluation benchmark"]
)

with chat_tab:
    st.markdown("### Ask your document")
    st.markdown('<div class="small-muted">Ask naturally in the language you are comfortable with.</div>', unsafe_allow_html=True)

    if not st.session_state.chunks:
        st.markdown(
            """
            <div class="info-card">
              <strong>Start with a document</strong><br>
              Upload a PDF or TXT file in the left panel, then click <b>Index this document</b>.
              Your document must contain selectable text; scanned PDFs need OCR first.
            </div>
            """,
            unsafe_allow_html=True,
        )

    for item in st.session_state.history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    question = st.chat_input("Ask a question about your document…", disabled=not bool(st.session_state.chunks))
    if question:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your document and composing an answer..."):
                    result, agent_trace, hits = run_agent(
                        question,
                        st.session_state.chunks,
                        st.session_state.vectors,
                        top_k,
                        model,
                        use_reranker=use_reranker,
                        reranker_model=reranker_model,
                    )
                st.markdown(result)
                with st.expander("🤖 Agent execution trace"):
                    for step_no, step in enumerate(agent_trace, 1):
                        st.markdown(f"{step_no}. {step}")
                if hits:
                    with st.expander("📚 View retrieved evidence"):
                        for idx, (chunk, score) in enumerate(hits, 1):
                            st.markdown(f"**Passage {idx} · reranker score {score:.4f}**" if use_reranker else f"**Passage {idx} · hybrid RRF score {score:.4f}**")
                            st.write(chunk)
                st.session_state.history.append({"role": "assistant", "content": result})
            except Exception as exc:
                st.error(f"Could not generate an answer: {exc}")

with tools_tab:
    st.markdown("### Turn your material into learning resources")
    st.markdown('<div class="small-muted">Tools use the currently indexed document as their source.</div>', unsafe_allow_html=True)
    if not st.session_state.chunks:
        st.info("Index a document first to use the learning tools.")
    else:
        source = "\n\n".join(st.session_state.chunks)
        left, right = st.columns(2)
        with left:
            st.markdown('<div class="info-card"><strong>📝 Quiz generator</strong><br><span class="small-muted">Create five source-grounded multiple-choice questions.</span></div>', unsafe_allow_html=True)
            if st.button("Generate a quiz", key="quiz_btn", use_container_width=True):
                try:
                    with st.spinner("Creating your quiz..."):
                        st.session_state["quiz_result"] = make_quiz(source, model=model)
                except Exception as exc:
                    st.error(f"Quiz generation failed: {exc}")
            if st.session_state.get("quiz_result"):
                st.markdown(st.session_state["quiz_result"])
        with right:
            st.markdown('<div class="info-card"><strong>📚 Smart summary</strong><br><span class="small-muted">Get the core ideas, key terms and takeaways.</span></div>', unsafe_allow_html=True)
            if st.button("Summarize document", key="summary_btn", use_container_width=True):
                try:
                    with st.spinner("Summarizing your document..."):
                        st.session_state["summary_result"] = summarize_text(source, model=model)
                except Exception as exc:
                    st.error(f"Summarization failed: {exc}")
            if st.session_state.get("summary_result"):
                st.markdown(st.session_state["summary_result"])

with eval_tab:
    st.markdown("### Does phrasing change the answer?")
    st.markdown(
        '<div class="small-muted">Compare two differently phrased questions about the same concept. '
        'The local model judges whether the answers preserve the same facts.</div>',
        unsafe_allow_html=True,
    )
    q1 = st.text_input("Question A", "What is the main idea of this document?")
    q2 = st.text_input("Question B", "ഈ ഡോക്യുമെന്റിന്റെ പ്രധാന ആശയം എന്താണ്?")
    if st.button("Run consistency test", disabled=not bool(st.session_state.chunks)):
        try:
            with st.spinner("Retrieving evidence, generating answers and comparing them..."):
                h1 = retrieve(q1, st.session_state.chunks, st.session_state.vectors, top_k)
                h2 = retrieve(q2, st.session_state.chunks, st.session_state.vectors, top_k)
                a1 = answer_question(q1, h1, model=model)
                a2 = answer_question(q2, h2, model=model)
                verdict = evaluate_answer_pair(q1, a1, q2, a2, model=model)
            st.markdown("**Answer A**")
            st.write(a1)
            st.markdown("**Answer B**")
            st.write(a2)
            st.markdown("**Judge report**")
            st.info(verdict)
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")


with benchmark_tab:
    st.markdown("### BhashaAI reliability benchmark")
    st.markdown(
        '<div class="small-muted">Run a repeatable, document-specific test set against the currently indexed PDF. '
        'Metrics below are computed from your labels and model outputs; they are not universal model accuracy.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-card">
          <strong>How to use this lab</strong><br>
          Create test cases with the expected agent route, key terms that should appear in retrieved
          passages, key terms expected in the answer, and whether the system should refuse.
          Review the labels against your PDF before running the benchmark.
        </div>
        """,
        unsafe_allow_html=True,
    )

    template = [
        {
            "id": "replace-with-unique-id",
            "question": "Write a question whose answer is clearly present in your PDF",
            "expected_route": "qa",
            "expected_source_keywords": ["add", "terms", "from", "the", "relevant", "PDF passage"],
            "expected_answer_keywords": ["add", "important", "answer", "terms"],
            "should_refuse": False
        },
        {
            "id": "out-of-document-question",
            "question": "Ask something that is definitely not covered by your PDF",
            "expected_route": "qa",
            "expected_source_keywords": [],
            "expected_answer_keywords": [],
            "should_refuse": True
        },
        {
            "id": "quiz-routing",
            "question": "Create a quiz from this document",
            "expected_route": "quiz",
            "expected_source_keywords": [],
            "expected_answer_keywords": [],
            "should_refuse": False
        },
        {
            "id": "summary-routing",
            "question": "Summarize this document",
            "expected_route": "summary",
            "expected_source_keywords": [],
            "expected_answer_keywords": [],
            "should_refuse": False
        }
    ]

    st.caption("Edit the example terms so they match your actual PDF. Remove any test case you have not verified.")
    dataset_text = st.text_area(
        "Benchmark dataset (JSON)",
        value=json.dumps(template, ensure_ascii=False, indent=2),
        height=330,
        help="Each case needs id, question, expected_route. Optional fields: expected_source_keywords, expected_answer_keywords, should_refuse."
    )

    run_disabled = not bool(st.session_state.chunks)
    if st.button("▶ Run benchmark", type="primary", disabled=run_disabled):
        try:
            cases = json.loads(dataset_text)
            if not isinstance(cases, list) or not cases:
                raise ValueError("Dataset must be a non-empty JSON list.")
            allowed_routes = {"qa", "quiz", "summary"}
            rows = []
            progress = st.progress(0)
            status = st.empty()

            for case_index, case in enumerate(cases):
                for required in ("id", "question", "expected_route"):
                    if required not in case:
                        raise ValueError(f"Test case {case_index + 1} is missing '{required}'.")
                expected_route = str(case["expected_route"]).lower().strip()
                if expected_route not in allowed_routes:
                    raise ValueError(f"Invalid expected_route in {case['id']}: use qa, quiz, or summary.")

                status.write(f"Running {case_index + 1}/{len(cases)}: {case['id']}")
                answer, trace, hits = run_agent(
                    str(case["question"]),
                    st.session_state.chunks,
                    st.session_state.vectors,
                    top_k,
                    model,
                    use_reranker=use_reranker,
                    reranker_model=reranker_model,
                )

                route_line = next((x for x in trace if x.startswith("Intent classifier")), "")
                actual_route = route_line.split("→", 1)[-1].strip() if "→" in route_line else "unknown"
                route_correct = actual_route == expected_route

                source_keywords = [str(x).lower() for x in case.get("expected_source_keywords", [])]
                source_recall = None
                baseline_recall = None
                reranked_recall = None
                if source_keywords and expected_route == "qa":
                    baseline_hits = retrieve(
                        str(case["question"]),
                        st.session_state.chunks,
                        st.session_state.vectors,
                        top_k,
                    )
                    baseline_text = " ".join(text for text, _ in baseline_hits).lower()
                    baseline_recall = sum(kw in baseline_text for kw in source_keywords) / len(source_keywords)

                    selected_text = " ".join(text for text, _ in hits).lower()
                    selected_recall = sum(kw in selected_text for kw in source_keywords) / len(source_keywords)
                    if use_reranker:
                        reranked_recall = selected_recall
                        source_recall = reranked_recall
                    else:
                        baseline_recall = selected_recall
                        source_recall = selected_recall

                answer_keywords = [str(x).lower() for x in case.get("expected_answer_keywords", [])]
                answer_lower = answer.lower()
                answer_matched = [kw for kw in answer_keywords if kw in answer_lower]
                answer_coverage = (len(answer_matched) / len(answer_keywords)) if answer_keywords else None

                refusal_markers = [
                    "not enough information", "does not provide enough", "couldn't find",
                    "cannot find", "not available in the document", "information is unavailable",
                    "unable to provide", "not mentioned in the document",
                    "not mentioned in any of the provided passages",
                    "not covered in the document", "not discussed in the document",
                    "cannot be determined from the document", "no relevant information",
                    "വിവരം ലഭ്യമല്ല", "വ്യക്തമാക്കുന്നില്ല"
                ]
                appears_refusal = any(marker in answer_lower for marker in refusal_markers)
                should_refuse = case.get("should_refuse", None)
                refusal_correct = (
                    appears_refusal == bool(should_refuse)
                    if should_refuse is not None else None
                )

                rows.append({
                    "test_id": str(case["id"]),
                    "expected_route": expected_route,
                    "actual_route": actual_route,
                    "route_correct": route_correct,
                    "retrieval_keyword_recall": source_recall,
                    "baseline_retrieval_keyword_recall": baseline_recall,
                    "reranked_retrieval_keyword_recall": reranked_recall,
                    "answer_keyword_coverage": answer_coverage,
                    "should_refuse": should_refuse,
                    "detected_refusal": appears_refusal,
                    "refusal_correct": refusal_correct,
                    "answer": answer,
                    "trace": " | ".join(trace),
                    "retrieved_passages": len(hits),
                })
                progress.progress((case_index + 1) / len(cases))

            st.session_state["benchmark_rows"] = rows
            status.success("Benchmark completed.")
        except Exception as exc:
            st.error(f"Benchmark could not run: {exc}")

    rows = st.session_state.get("benchmark_rows")
    if rows:
        df = pd.DataFrame(rows)
        route_score = 100 * sum(bool(r["route_correct"]) for r in rows) / len(rows)
        refusal_rows = [r for r in rows if r["refusal_correct"] is not None]
        refusal_score = (
            100 * sum(bool(r["refusal_correct"]) for r in refusal_rows) / len(refusal_rows)
            if refusal_rows else None
        )
        baseline_values = [r["baseline_retrieval_keyword_recall"] for r in rows if r["baseline_retrieval_keyword_recall"] is not None]
        reranked_values = [r["reranked_retrieval_keyword_recall"] for r in rows if r["reranked_retrieval_keyword_recall"] is not None]
        answer_values = [r["answer_keyword_coverage"] for r in rows if r["answer_keyword_coverage"] is not None]

        st.markdown("#### Results")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test cases", len(rows))
        c2.metric("Agent route accuracy", f"{route_score:.1f}%")
        c3.metric("Hybrid baseline recall", f"{100 * sum(baseline_values) / len(baseline_values):.1f}%" if baseline_values else "N/A")
        c4.metric("Reranked recall", f"{100 * sum(reranked_values) / len(reranked_values):.1f}%" if reranked_values else "N/A")
        if answer_values:
            st.metric("Answer keyword coverage", f"{100 * sum(answer_values) / len(answer_values):.1f}%")
        if baseline_values and reranked_values:
            baseline_avg = sum(baseline_values) / len(baseline_values)
            reranked_avg = sum(reranked_values) / len(reranked_values)
            st.metric("Reranking change", f"{(reranked_avg - baseline_avg) * 100:+.1f} percentage points")
        if refusal_score is not None:
            st.metric("Refusal classification accuracy", f"{refusal_score:.1f}%")

        st.caption(
            "Hybrid retrieval combines semantic embeddings and BM25 keyword ranking using Reciprocal Rank Fusion. Hybrid baseline recall measures labelled terms in the original RRF top-k. Reranked recall measures the same terms in the cross-encoder-selected top-k. These are label-dependent lexical proxies, not semantic relevance or proof of answer quality. "
            "Answer keyword coverage checks labelled terms in generated answers. Refusal accuracy uses "
            "simple phrase matching and is only a rough signal. None of these alone proves faithfulness."
        )
        display_df = df.drop(columns=["answer", "trace"])
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        with st.expander("Inspect individual model outputs"):
            for row in rows:
                st.markdown(f"**{row['test_id']}** · expected {row['expected_route']} / actual {row['actual_route']}")
                st.write(row["answer"])
                st.caption(row["trace"])

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download benchmark results (CSV)",
            data=csv_data,
            file_name="bhashaai_benchmark_results.csv",
            mime="text/csv",
        )
    elif not run_disabled:
        st.info("Edit and review the dataset, then run the benchmark.")
    else:
        st.info("Index a PDF/TXT document before running the benchmark.")

st.markdown("---")
st.markdown(
    '<div class="small-muted" style="text-align:center">BhashaAI · Local-first multilingual learning assistant · Built for transparent, evidence-grounded answers</div>',
    unsafe_allow_html=True,
)
