# BhashaAI 🌍

**A local-first, multilingual, document-grounded AI learning assistant.**

BhashaAI lets users upload PDF or TXT learning material, ask questions in their preferred language, and create study resources from the uploaded content. It uses a local Ollama model and a Retrieval-Augmented Generation (RAG) pipeline designed to keep document processing and inference on the user's machine.

> **Project status:** Working prototype / portfolio project. The evaluation dashboard is included, but the current starter benchmark is small. Treat its scores as development signals—not production-grade performance claims.

## Highlights

- **Document Q&A:** Upload a PDF or TXT file and ask questions grounded in its content.
- **Hybrid retrieval:** Combines semantic vector search with BM25 keyword search.
- **Reciprocal Rank Fusion (RRF):** Fuses the dense and lexical rankings into one candidate ranking.
- **Local inference:** Uses Ollama for chat and embeddings; no OpenAI API key is required for the local workflow.
- **Learning tools:** Generate quizzes and summaries from the active document.
- **Agent workflow:** Uses LangGraph to route requests and expose an execution trace.
- **Evaluation dashboard:** Run labelled test cases and inspect routing, retrieval-keyword, answer-keyword, and refusal-classification metrics.
- **Multilingual goal:** Designed for questions in English and Indian languages. Quality depends on the document, model, and language.

## Architecture

```text
                  User question
                       |
                       v
                 LangGraph router
                       |
                       v
                Hybrid retrieval
                  /          \
                 v            v
          Dense retrieval    BM25
          (Ollama vectors)  (keywords)
                 \            /
                  v          v
                 Reciprocal Rank
                   Fusion (RRF)
                       |
                       v
              Top-k evidence passages
                       |
                       v
                Local Ollama LLM
                       |
                       v
             Evidence-grounded response
```

The same application also provides quiz generation, document summarisation, and an evaluation workflow.

## Technology

| Component | Technology |
|---|---|
| User interface | Streamlit |
| Language model runtime | Ollama |
| Default chat model | `llama3.2:3b` |
| Default embedding model | `nomic-embed-text` |
| Agent orchestration | LangGraph |
| Dense retrieval | NumPy cosine similarity over local embeddings |
| Lexical retrieval | BM25 (`rank-bm25`) |
| Ranking fusion | Reciprocal Rank Fusion |
| PDF extraction | pypdf |
| Evaluation tables / exports | pandas |

### Optional reranking experiment

A multilingual cross-encoder (`BAAI/bge-reranker-v2-m3`) was explored as an optional second-stage reranker. Its model weights are large (roughly 2.3 GB) and require a first-time download. **It is not required to run the core Hybrid RAG application.** Leave the reranker disabled unless you have downloaded the model and want to test it. Its Python dependency is kept separate in `requirements-reranker.txt`.

## Requirements

- macOS, Linux, or Windows
- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed and running
- The chat and embedding models pulled into Ollama

Pull the default models:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Confirm they are available:

```bash
ollama list
```

## Run locally

### 1. Clone the repository

Replace `YOUR_GITHUB_USERNAME` with your GitHub username:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/BhashaAI.git
cd BhashaAI
```

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The cross-encoder reranker is optional. Do not install its extra Python dependency unless you intend to use it:

```bash
python -m pip install -r requirements-reranker.txt
```

### 4. Start Ollama

Open the Ollama desktop application. If the Ollama service is not already running, start it in a separate terminal:

```bash
ollama serve
```

If the service is already running, do not start a second instance.

### 5. Launch BhashaAI

```bash
python -m streamlit run app.py
```

Streamlit prints a local address, usually:

```text
http://localhost:8501
```

Open that address in your browser.

## How to use

1. Choose the local Ollama chat model in the sidebar (default: `llama3.2:3b`).
2. Upload a PDF or TXT learning document.
3. Select **Index this document** and wait for indexing to finish.
4. Ask a question about the active document.
5. Open the retrieved-evidence section to inspect the passages used for the answer.
6. Use the learning tools to generate a quiz or summary.
7. Open the evaluation area to run the supplied test cases and inspect individual outputs.

For best results, start with text-based PDFs. Scanned/image-only PDFs may require OCR before their contents can be extracted.

## Evaluation

The evaluation dashboard is intended to make development measurable. It can report:

- **Agent route accuracy:** whether the selected workflow matches the labelled expected route.
- **Evidence keyword recall:** whether manually labelled source keywords appear in retrieved passages.
- **Answer keyword coverage:** whether labelled expected terms appear in the generated answer.
- **Refusal classification accuracy:** whether the simple refusal detector matches the test label.

### Important interpretation notes

- The starter dataset contains only a few example cases. Expand it with manually checked questions before drawing conclusions.
- Keyword recall and keyword coverage are lexical proxy metrics. They do not prove semantic relevance, factual correctness, or faithfulness.
- Refusal classification currently uses phrase matching; it can miss valid refusals or misclassify answers.
- Inspect the retrieved passages and generated answers for every important test case.
- Compare retrieval changes using the same documents and test questions.

Do not advertise a benchmark percentage as a general model accuracy figure unless it has been measured on a sufficiently large, representative, human-validated test set.

## Project structure

```text
BhashaAI/
├── app.py
├── bhasha_ai/
│   ├── __init__.py
│   └── core.py
├── data/
│   └── eval_dataset_template.json
├── tests/
│   └── test_chunking.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Your local project may contain additional files. Do not commit virtual environments, private documents, local secrets, or generated caches.

## Privacy and security

- The core workflow is designed to run locally through Ollama.
- Uploaded learning documents are processed by the local application; do not upload private or copyrighted material to a public repository.
- Never commit `.env`, API keys, passwords, tokens, private PDFs, or personal data.
- If an API key has ever been exposed in a screenshot, chat, terminal log, or Git history, revoke it and create a replacement. Do not rely on deleting the visible text alone.
- Keep `.env.example` limited to placeholder values. The local `.env` file must remain untracked.

## Current limitations

- Retrieval and answer quality depend on chunking, the embedding model, the chat model, and the source document.
- BM25 uses lightweight tokenisation; language-specific tokenisation may improve retrieval for some Indian languages.
- The evaluation set is currently small and requires expansion and human validation.
- The current refusal evaluator is phrase-based, not a complete hallucination detector.
- Cross-encoder reranking is optional and requires a separate large model download.
- OCR for scanned PDFs is not included in the basic workflow.

## Roadmap

- [ ] Expand the manually validated evaluation dataset.
- [ ] Add English, Hindi, Hinglish, and Malayalam evaluation cases.
- [ ] Improve language-aware tokenisation and retrieval.
- [ ] Add claim-level evidence/faithfulness checks.
- [ ] Compare hybrid retrieval and optional reranking on the same benchmark.
- [ ] Add automated tests for ingestion, retrieval, routing, and refusal behaviour.
- [ ] Record a short end-to-end demonstration.

## Contributing

Issues and suggestions are welcome. For a useful bug report, include the operating system, Python version, Ollama model names, steps to reproduce, and the error message. **Do not include API keys, private documents, or personal data.**

## License

No license has been specified yet. Unless a license is added to this repository, the default copyright rules apply and others do not automatically receive permission to reuse, modify, or distribute the code.
