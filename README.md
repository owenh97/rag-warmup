# rag-warmup

![demo](assets/rag_demo.gif)

```mermaid
flowchart LR
    subgraph Indexing["Indexing — run once"]
        D[Documents] --> C[Chunk] --> E1[Embed<br/>nomic-embed-text] --> V[(pgvector)]
    end
    subgraph Query["Query — per question"]
        Q[Question] --> E2[Embed] --> R[Retrieve<br/>cosine + source filter]
        V --> R
        R --> T{Close enough?}
        T -->|no| IDK["I don't know"]
        T -->|yes| P[Prompt + context] --> L[qwen3:4b] --> A[Answer]
    end
```

A local Retrieval-Augmented Generation (RAG) system I built to understand RAG.

Built from scratch first (plain Python, no framework), then deliberately rebuilt with LangChain so I could see exactly what the framework was hiding. Everything runs locally: no need for API keys.

**Stack:** Python · Ollama (`nomic-embed-text` + `qwen3:4b-instruct`) · PostgreSQL + pgvector · LangChain · FastAPI

---

## Thought process

RAG, stripped of frameworks: 

RAG is four moves:

1. **Chunk** — cut documents into small, single-idea pieces.
2. **Embed** — turn each piece into a vector (a list of numbers that captures meaning).
3. **Retrieve** — turn the question into a vector too, find the closest pieces by similarity.
4. **Generate** — hand those pieces to a language model and let it write the answer.

In a nutshell: the LLM is too general, because it is trained on universal data. It's great with words but hasn't read our documents. That's why we need RAG.

## The two passes

**Pass 1 — from scratch (`rag.py`, `load.py`).**
No framework yet. I wrote the embedding call, the cosine similarity with numpy, the retrieval loop, the prompt

Some things to note down:
- **Cosine measures direction, not distance.** Two sentences about the same topic point the same way even if one vector is longer. We compare the angle, so length (often just text length) doesn't fool us.
- **Why a vector database exists.** My first version re-embedded every document on every startup and brute-forced the search. Fine for 8 chunks but not ideal for scaling up. So that's why pgvector exists, because we want to embed once and search fast.

**Pass 2 — with LangChain (`lc_rag.py`, `lc_load.py`).**
Then I rebuilt the exact same system with LangChain + pgvector. `similarity_search` is basically `retrieve()`. The framework collapsed dozens of lines into a handful, that way I understood precisely what those compressed lines were about, including the trade-off, where we give up transparency for convenience.

## Design decisions I thought about

- **Relevance threshold, not blind top-k.** Returning the 3 closest chunks always hands back 3 chunks, even for a question the documents   can't answer. I added a distance threshold so that if even the best match is too far, the system says "I don't know" instead of making something up. I tuned the threshold by reading the real distances (in-doc questions scored ~0.39, out-of-doc ~0.59).
- **Multi-tenant retrieval via metadata.** Tested with two documents (beach rules, gym rules) that share topics, both ban glass, both restrict pets, initially the system started blending them into one confused answer. The fix was tagging every chunk with its `source` and
filtering retrieval to one source at a time.

## Things that broke and I stumbled upon

- **Silent name mismatches.** Typing `bondi beach rules` instead of `bondi_beach_rules` returned zero results with no error, identical to "nothing relevant exists." 
- **"Similarity" scores that are actually distances.** The method is called `similarity_search_with_score`, but for pgvector the number is a *distance (lower = closer)*. We can't trust the name, but we check whether our known-best match scores high or low, and read it off the data.

The habit underneath all of these: **when the framework says "nothing," drop below it and look at the raw data, instead of blinding trusting it**

## Running it

Requires [Ollama](https://ollama.com) running locally with the models pulled, and PostgreSQL with the pgvector extension.

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct

# install deps
uv sync

# load documents into the vector store (run once)
uv run lc_load.py

# run the API
uv run uvicorn app:app --reload
# then open http://localhost:8000/docs to try it
```

## What's next

- A web chat UI in front of the API
- Conversation memory (it's currently stateless — every question starts fresh)
- Smarter retrieval (re-ranking, query rewriting)

---

Built as a learning project, where the goal was understanding rather than a product