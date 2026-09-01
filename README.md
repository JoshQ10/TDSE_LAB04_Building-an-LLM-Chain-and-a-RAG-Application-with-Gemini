# TDSE Lab 04 — Building an LLM Chain and a RAG Application with Gemini

## Objective and use case

This project extends the workshop's RAG architecture pattern (LLM + embeddings + LangChain + Chroma) to a new document collection and implements two architectures — a **two-step RAG chain** and a **RAG agent** — that answer questions grounded in retrieved evidence.

**Selected use case:** a small technical Q&A assistant over the official documentation of the exact stack this lab is built on — the Gemini API (models and embeddings), LangChain's RAG pattern, and Chroma. The assistant should answer practical questions about *this stack* (which embedding model to use, how a RAG chain is structured, what Chroma stores, which Gemini Flash models exist) and explicitly say when a question falls outside the indexed documentation instead of guessing.

## Document collection

Four public, openly licensed technical documentation pages, loaded live at runtime via LangChain's `WebBaseLoader`:

| `source_id` | Title | URL |
|---|---|---|
| `gemini-embeddings` | Embeddings \| Gemini API \| Google AI for Developers | <https://ai.google.dev/gemini-api/docs/embeddings> |
| `gemini-models` | Gemini models \| Google AI for Developers | <https://ai.google.dev/gemini-api/docs/models> |
| `langchain-rag` | Retrieval Augmented Generation (RAG) — LangChain Docs | <https://docs.langchain.com/oss/python/langchain/rag> |
| `chroma-intro` | Introduction — Chroma Docs | <https://docs.trychroma.com/docs/overview/introduction> |

**Why these sources:** they are public vendor documentation (no confidential or personal data), they cover complementary aspects of the same domain (models, embeddings, orchestration pattern, vector store), and — because the domain is narrow and specific — they naturally produce questions with three different retrieval outcomes (clearly answered, partially answered, unanswerable), which the evaluation in this lab requires. They are also directly useful: the resulting app is a practical assistant for the same stack used to build it.

Each loaded chunk keeps `title`, `url`, and `source_id` as metadata, so every retrieved piece of evidence can be traced back to its origin.

## Architecture

```mermaid
flowchart LR
    A[Public sources\nGemini / LangChain / Chroma docs] --> B[Document loading\nWebBaseLoader]
    B --> C[Chunking\nRecursiveCharacterTextSplitter]
    C --> D[Gemini embeddings\nmodels/gemini-embedding-001]
    D --> E[(Chroma\nlocal vector store)]
    E --> F[Retrieval\ntop-k similarity search]
    F --> G[Gemini response\ngemini-2.5-flash]
    G --> H[Answer + cited sources]
```

Two ways to go from "question" to "answer" are implemented on top of the same retriever and vector store:

- **RAG chain** (`run_rag_chain`): a fixed pipeline — retrieve → build prompt with context → generate — implemented with LangChain's LCEL (`|` composition).
- **RAG agent** (`run_rag_agent`): the retriever is exposed as a tool (`create_retriever_tool`) to a ReAct-style agent (`langgraph.prebuilt.create_react_agent`) that decides on its own whether/when to call it.

## Installation and execution

1. Clone the repository and create a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Get a free Gemini API key at <https://aistudio.google.com/apikey> (no paid plan required for this lab, within free-tier quotas).

3. Copy `.env.example` to `.env` and fill in your key:

   ```bash
   cp .env.example .env
   ```

4. Launch Jupyter and run `notebooks/rag_application.ipynb` top to bottom:

   ```bash
   jupyter notebook notebooks/rag_application.ipynb
   ```

   The first run builds a local Chroma database under `data/chroma_db/` (git-ignored — it is recreated automatically every time the notebook runs, so it is not committed to the repository).

## Required environment variables

Defined in `.env` (see `.env.example`, never commit real values):

| Variable | Purpose | Default used in this lab |
|---|---|---|
| `GOOGLE_API_KEY` | Gemini Developer API key | — (required, no default) |
| `GEMINI_CHAT_MODEL` | Gemini chat model for generation | `gemini-2.5-flash` |
| `GEMINI_EMBEDDING_MODEL` | Gemini embedding model | `models/gemini-embedding-001` |

## Models used

- **Chat / generation:** `gemini-2.5-flash` (Gemini Developer API free tier).
- **Embeddings:** `models/gemini-embedding-001`.

Both are configurable via environment variables without touching the notebook code.

## Key design decisions

- **Chunking — `chunk_size=1000`, `chunk_overlap=150`:** the source pages mix long explanatory prose with code snippets and tables. 1000 characters is large enough to keep an explanation or snippet intact; a 15% overlap prevents a rule and its justification from landing in two disconnected chunks.
- **`top_k=4`:** with only 4 narrow-domain sources, 4 chunks are enough to bring in the primary source plus supporting context without diluting the prompt with irrelevant text.
- **Metadata-first loading:** `title`, `url`, and `source_id` are attached to every `Document` at load time (before splitting), so they propagate to every chunk and every retrieval result can be traced to its source.
- **Strict grounding prompt:** the chain's prompt explicitly instructs Gemini to answer only from the retrieved context, to name what is missing rather than guess when context is insufficient, and to cite `source_id`s — this is what makes the "unanswerable" evaluation case behave correctly instead of hallucinating.
- **Agent as a thin wrapper over the same retriever:** the agent reuses the exact same `retriever` as the chain (via `create_retriever_tool`), so any behavioral difference between the two architectures comes from *when/how* retrieval is invoked, not from a different knowledge base.

## Evaluation

Three questions were run through both architectures (see Section 5 of the notebook, `eval_df`):

| Question | Retrieved source | Result | Grounded? | Observation |
|---|---|---|---|---|
| What is the name of the Gemini embedding model recommended for text, and what task types does it support? | `gemini-embeddings` | _fill in after running the notebook_ | | |
| How should I choose the chunk size and top-k for a Chroma-backed RAG chain built with LangChain and Gemini? | `langchain-rag`, `chroma-intro` | _fill in after running the notebook_ | | |
| What is the pricing difference between Pinecone and Weaviate for a production vector database? | _(none expected)_ | _fill in after running the notebook_ | | |

> Run `notebooks/rag_application.ipynb` end to end with a valid `GOOGLE_API_KEY`, inspect `eval_df` (retrieved chunks + both answers), and replace the placeholders above with the actual results.

**One case where retrieval worked well:** _fill in after running._
**One failure / limitation:** _fill in after running._
**One possible improvement:** _fill in after running._

## RAG chain vs. RAG agent — comparison

Run in the notebook on the same question ("What embedding model does the Gemini API provide for text, and what is it called?"):

- **Did both retrieve information?** _fill in after running._
- **Did they use the same sources?** _fill in after running._
- **Did they produce similarly grounded answers?** _fill in after running._
- **Which architecture is simpler / more appropriate for this use case?** _fill in after running._

## Limitations and possible improvements

- **Live web loading:** sources are fetched over HTTP at notebook run time (`WebBaseLoader`), so results depend on the pages being reachable and unchanged; a production version would cache raw HTML in `data/` for reproducibility.
- **Thin source content:** the Chroma introduction page is a short landing page, so it contributes few, broad chunks compared to the two Gemini API pages — retrieval for Chroma-specific questions is weaker than for embeddings/model questions.
- **No re-ranking:** retrieval is plain cosine similarity top-k with no re-ranking or hybrid (keyword + vector) search, which can miss chunks that are relevant but lexically/semantically distant from the question.
- **Possible improvement:** add a re-ranking step (e.g. cross-encoder or an LLM-based re-ranker) after the initial similarity search, and/or expand the collection with a few more pages (e.g. Chroma's "Getting Started" and LangChain's retriever concepts page) to reduce the thin-source imbalance.

## Repository structure

```
repository/
├── notebooks/
│   └── rag_application.ipynb
├── data/                 # Chroma DB is created here at runtime (git-ignored)
├── README.md
├── requirements.txt
├── .env.example
└── .gitignore
```
