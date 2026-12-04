# Implementation Note: RAG Q&A on "India's Health Transformation"

**GitHub repository:** https://github.com/co24btech11007-dot/rag-health-qa

## 1. Choices

### Embedding model: `BAAI/bge-small-en-v1.5`
- **Why:** strong retrieval quality for its size (33M parameters, 384 dimensions), free, and runs
  locally on a CPU, so embedding needs no API key, has no rate limits, and the index stays the same
  across runs. The corpus is a single English page (~5,600 words), so a large or multilingual model
  would add cost without benefit.
- **How it is used:** passages are embedded as-is; questions get BGE's retrieval instruction
  prefix. All vectors are L2-normalised, so cosine similarity = dot product.
- **A problem I found:** the model reads at most 512 tokens, and three of my 200-500 word chunks were
  longer than that (up to 769 tokens), so their endings would have been dropped silently. I kept the
  chunks (the unit given to the LLM) but embed **each section of a chunk separately** and score a
  chunk by its best-matching section (max-sim). This stays within the limit with no truncation
  and no change to chunk sizes.

### Storage / index: NumPy files
- `embeddings.npy` (38 × 384 float32), `vector_chunk_ids.npy` (row → chunk) and `index_meta.json`
  (model name + SHA-256 of the chunk text, so a stale index rebuilds itself). Chunk text and metadata
  live in `chunks.json`.
- **Why not FAISS/Chroma:** with 38 vectors, exact search is one matrix-vector product
  (well under a millisecond). A vector DB adds a dependency and hides the very
  step the assignment asks to show. If the corpus grew to many documents, I would move to FAISS
  (`IndexFlatIP`, then HNSW) behind the same `Retriever.search()` interface.

### Chunking
Chunks are built from the page's own sections, with a heading hierarchy recovered from the
headings' background colours. A dynamic program picks the grouping that keeps every chunk within
200-500 words while crossing as few (and as unimportant) headings as possible. The result is 20
chunks of 214-475 words that line up with the schemes (AB-PMJAY, AAM, PM-ABHIM, ABDM, NHM
programmes, ...).

### LLM and prompt design: Gemini `gemini-3.5-flash-lite`
- **Why:** free API tier, fast (~3 s per answer), and good at short extractive answers. I first
  planned `gemini-2.5-flash`, but it returned 404 ("no longer available to new users"). I tested three
  current models and picked the fastest. The model is a setting in `.env`.
- **Settings:** temperature 0, 60 s timeout, retries with backoff on 429/5xx, and a fallback that shows
  the retrieved passages if generation fails.
- **Prompt:** a system instruction plus the top-5 chunks as numbered passages
  (`[n] Section: <breadcrumb title>` + text) and the question. Rules: only use the passages; copy
  figures and qualifiers ("as of June 5, 2026") exactly; cite `[n]` after every fact; 1-4 sentences or
  short bullets; reply with an exact refusal sentence if the answer is absent; answer only the
  covered part of a partly covered question; never state a count of items it cannot fully list. A
  one-shot format example fixed missing citations: before it, 1 of 3 runs of the same question had
  none; after it, 12/12 runs had them.
- **Two guards against hallucination:** (1) if the best retrieval score is below 0.57, the LLM is
  not called at all; (2) near-topic questions that pass the threshold ("healthcare in the US",
  "name of the Health Minister", "2026 health budget as % of GDP") are refused by the LLM itself.

### How I checked it
- `eval_retrieval.py`: 27 reworded questions, each labelled with its gold section. hit@1 96%, hit@5
  100%, MRR 0.98. The score distributions of 8 off-topic questions were used to set the threshold.
- `eval_answers.py`: 11 answerable questions (the answer must contain the exact fact and a
  citation) + 4 that must be refused: 15/15 on the latest run.
- Testing found two real bugs, both fixed: the Pillar 3 chunk ranked 5th for "four pillars"
  (TOP_K raised from 4 to 5, and the prompt now forbids partial lists presented as complete), and
  the truncation issue above.

## 2. What I had to learn or research

- I didn't know embedding models truncate input. I only noticed because I counted tokens per chunk and 
  found three chunks over bge-small's 512-token limit, which led me to embed each section separately.
- How retrieval-augmented generation fits together, and why retrieval quality has to be measured
  separately from answer quality (hit@k, MRR).
- Embedding-model details that matter in practice: query instructions for BGE, normalisation so that
  dot product = cosine, and the 512-token input limit (checked with the model's tokenizer).
- `temperature = 0` isn't fully deterministic: repeated runs of the same question gave slightly
  different answers, and one in three dropped its citations. I read that this is likely due to
  non-determinism in how the model is served (e.g. batching). Adding a one-shot format example to
  the prompt fixed the citations (12/12 runs).
- Reading the structure of a real government web page (finding the content container and the
  heading levels from inline styles) instead of using generic HTML-to-text.
- Framing chunking as an optimisation problem and solving it with dynamic programming.
- Prompting for grounded answers: refusal sentences, citation formats, partial answers, and why
  instructions alone are not enough without a retrieval threshold.
- The Gemini API (`google-genai` SDK), model availability and free-tier rate limits.

## 3. Limitations

- **Infographics:** 22 images without alt text; facts shown only in images are not searchable.
- **Threshold margin is small** (best off-topic 0.555 vs weakest in-scope 0.596). Near-topic
  questions depend on the LLM refusing.
- **Small, hand-written evaluation sets**; the LLM is not fully deterministic even at temperature 0,
  and the lite model made one copying slip ("Mentri" for "Mantri").
- **Citations are parsed but not verified:** nothing checks automatically that a cited passage
  actually contains the claim.

## 4. What I would improve with 2 more days

1. **OCR the infographics** (e.g. Tesseract or a vision model) and add their text as extra sections,
   with the image noted as the source.
2. **Hybrid retrieval:** add BM25 keyword scoring and combine it with the vector scores (reciprocal
   rank fusion). This helps exact-term queries such as scheme acronyms and phone numbers.
3. **A reranker** (e.g. `bge-reranker-base`) over the top 10-20 to improve ranking and allow a smaller k.
4. **Automatic answer checks:** verify each cited sentence against its passage (string match for
   numbers, or an LLM-as-judge) and use a larger generated test set.
5. **Structured output** (JSON with answer + cited passage ids) instead of parsing `[n]` from text,
   plus streaming responses and simple conversation memory for follow-up questions in the UI.
