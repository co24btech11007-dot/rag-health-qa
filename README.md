# RAG Q&A Assistant: India's Health Transformation

**GitHub repository:** https://github.com/co24btech11007-dot/rag-health-qa

Ask questions about India's health sector and get short answers that are **grounded in a single
source**: the Press Information Bureau backgrounder
[*India's Health Transformation*](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2).
Answers cite the passages they come from, and questions the document does not cover are refused
instead of answered from the LLM's general knowledge.

```
Question> What does the Ayushman App let beneficiaries do?

Beneficiaries can use the Ayushman App to:
- Verify eligibility [1]
- Download Ayushman e-cards [1]
- Monitor wallet balances [1]
- Locate empanelled hospitals [1]
- Raise grievances [1]

Sources  (* = cited in the answer, score = cosine similarity)
 *[1] 0.80  Ayushman App
          One-stop hub for PM-JAY beneficiaries – Available on both Android and iOS in 19...
  [2] 0.68  Pillar 4: Digital Health Ecosystem Through Ayushman Bharat Digital Mission (ABDM)
  ...
```

**Stack:** Python (tested on 3.13) · BeautifulSoup · `BAAI/bge-small-en-v1.5` (sentence-transformers, runs
locally) · NumPy (vector index and cosine search) · Google Gemini (`gemini-3.5-flash-lite`) ·
CLI + Streamlit. No LangChain and no vector database: every step is short, plain Python.

---

## Setup and run

```bash
git clone https://github.com/co24btech11007-dot/rag-health-qa.git && cd rag-health-qa
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
# then put your free Gemini key (https://aistudio.google.com/apikey) in .env
```

The processed chunks and the embedding index are committed, so you can ask questions right away
(the first run downloads the ~130 MB embedding model):

```bash
python cli.py                                    # interactive
python cli.py "What is ABHA?"                    # one question
python cli.py --context "What is ABHA?"          # also print the retrieved chunk text
streamlit run app.py                             # web UI at http://localhost:8501
```

Rebuild everything from the PIB page, and run the evaluations:

```bash
python build_index.py --refetch     # download -> clean -> chunk -> embed
python -m scripts.eval_retrieval    # retrieval quality (no API key needed)
python -m scripts.eval_answers      # end-to-end answers incl. refusals (calls Gemini)
```

---

## Project layout

```
src/
  config.py      paths, model names, chunk limits, TOP_K, MIN_SCORE
  ingest.py      download the PIB page, extract and clean the text into sections
  chunk.py       group sections into 200-500 word chunks (dynamic programming)
  embed.py       embed chunks (one vector per section), save/load the index
  search.py      Retriever: cosine top-k with max-sim chunk scoring
  rag.py         prompt construction, Gemini call, refusal guards, citations
build_index.py   runs ingest -> chunk -> embed
cli.py           command-line interface
app.py           Streamlit interface
scripts/         eval_retrieval.py, eval_answers.py
data/
  raw/pib_2269699.html          cached copy of the source page
  processed/document.txt        cleaned text, one "## heading" per section
  processed/chunks.json         the chunks with metadata
  index/embeddings.npy          section vectors (float32, L2-normalised)
  index/vector_chunk_ids.npy    which chunk each vector belongs to
  index/index_meta.json         model name + content hash of the chunks
```

---

## 1. Ingestion and chunking

**Ingestion (`src/ingest.py`).** The page is downloaded once with `requests` and cached in
`data/raw/`, so every later run uses exactly the same input. BeautifulSoup reads only the
release body (`<div id="pibReleaseBody">`), which leaves out the site menu, header, footer and
share buttons. Reading stops at the "References" heading.

I inspected the HTML to find the document's structure. Headings are short `<p>` elements whose
text is all bold, and their **background colour encodes the level**:

| Colour | Level | Examples |
|---|---|---|
| navy `#153d63` | 1: top-level topic | *National Health Mission*, *Medical Education and Workforce* |
| other colour | 2: sub-topic | *Pillar 1: … (AB-PMJAY)*, *Mission Indradhanush*, *Tuberculosis* box |
| none | 3: minor head | *Maternal Health*, *Malaria* |

Paragraphs are cleaned (whitespace, non-breaking spaces, stray spaces before punctuation), and list
items keep a `- ` prefix. The result is 38 sections and about 5,600 words, with the headings the
assignment mentions (AB-PMJAY, Ayushman Arogya Mandirs, PM-ABHIM, ABDM, NHM programmes) intact.

**Chunking (`src/chunk.py`).** Chunks are built from **whole sections**, never fixed-size windows,
so a chunk never cuts a scheme's description in half. The challenge is that about half the
sections are shorter than 200 words, so some must be merged, and a naive "append to the next
one" rule mixes unrelated topics (e.g. the Ayushman App box with the AAM pillar).

So the grouping is chosen by a small **dynamic program** over the ordered sections that minimises:

- a hard limit: no chunk over **500** words
- a large penalty for any chunk under **200** words
- a cost for every heading *inside* a chunk, by level: crossing a top-level topic costs 10, a
  sub-topic 3, a minor head 1

The DP picks chunks that meet the size limits while crossing as few important headings as possible.
The result is **20 chunks of 214-475 words**. Examples: Pillar 1 stays together with its app box and
case study, "Eliminating Communicable Diseases" is merged with "Tuberculosis", and each pillar of
Ayushman Bharat is its own chunk. Sections over 500 words (none in this page) would be split at
paragraph boundaries with one paragraph of overlap. Each chunk stores an id, a breadcrumb title
(e.g. `National Health Mission > Malaria | Other Communicable Diseases`), its sections' texts and its
word count.

## 2. Embeddings: how and where they are stored

**Model.** `BAAI/bge-small-en-v1.5` (33M parameters, 384 dimensions) via sentence-transformers. It
runs on a CPU in seconds, needs no API key and is strong on retrieval benchmarks for its size. As
BGE recommends, questions (not passages) get the prefix
*"Represent this sentence for searching relevant passages: "*.

**Multi-vector chunks.** bge-small reads at most **512 tokens**. Measured with its tokenizer, three
chunks were longer than that (up to 769 tokens: numbers and scheme names split into many tokens),
so their endings would have been silently dropped. For example, the Ayushman App part of the
AB-PMJAY chunk could never have been retrieved. So each **section** of a chunk is embedded
separately (38 vectors, longest 444 tokens, none truncated), each prefixed with its breadcrumb so
short sections keep their context.

**Storage.** Plain files in `data/index/`: a `float32` NumPy matrix (38 × 384), an array mapping each
row to its chunk id, and a metadata file with the model name and a SHA-256 hash of the chunk text.
If the chunks change, the hash no longer matches and the index is rebuilt automatically. A vector
database would add a dependency without any benefit at 38 vectors.

## 3. Semantic search + RAG, end to end

1. **Embed the question** with the BGE query prefix and L2-normalise it. All vectors have length 1,
   so a **dot product is the cosine similarity**.
2. **Score**: `scores = E @ q` gives one similarity per section vector. A chunk's score is the
   **maximum** over its sections (`np.maximum.at`), i.e. a chunk is relevant if any of its sections
   matches.
3. **Top-k** (k = 5) chunks are returned, each with the section that matched best.
4. **Guard 1, retrieval threshold.** If the best score is below `MIN_SCORE = 0.57`, the
   question is answered with a fixed "not in the document" sentence **without calling the LLM**.
5. **Prompt.** A system instruction plus the chunks as numbered passages
   (`[1] Section: <title>` + full chunk text) and the question. The rules: use only the passages; copy
   numbers, dates and qualifiers exactly; cite `[n]` after every fact; answer in 1-4 sentences or
   short bullets; reply with an exact refusal sentence if the answer is absent; for partly covered
   questions, answer the covered part and say what is missing; never state a count of items you
   cannot fully list. A short example fixes the citation format.
6. **Generate** with Gemini at temperature 0 (60 s timeout, retries on 429/5xx).
7. **Guard 2, LLM refusal.** If the model returns the refusal sentence, the answer is marked as
   refused. This catches near-topic questions that pass the threshold (e.g. *"What is
   healthcare like in the United States?"* scores 0.63).
8. The `[n]` citations are parsed, and the CLI/UI show the answer plus every retrieved chunk with
   its similarity, the matched section and a snippet, marking the ones that were cited.

## Evaluation

| Check | Result |
|---|---|
| Retrieval, 27 paraphrased questions labelled with their gold section | hit@1 **96%**, hit@5 **100%**, MRR 0.98 |
| Off-topic questions stopped by the threshold | 7/8 (the 8th is near-topic and is refused by the LLM) |
| End-to-end: 11 answerable questions (exact fact + citation required) | 11/11 |
| End-to-end: 4 unanswerable questions (must be refused) | 4/4 |
| Answers that include citations (4 questions × 3 runs) | 12/12 |

LLM output is not perfectly deterministic even at temperature 0, so the end-to-end numbers come
from individual runs (one earlier run failed one question once; it did not repeat).

## Limitations

- **Infographics are not read.** The page has 22 images without alt text. Facts that appear only
  in them (e.g. medical-college numbers) cannot be retrieved.
- **The threshold is a coarse filter.** Off-topic and in-scope scores are close (0.555 vs 0.596), so
  near-topic questions rely on the LLM's refusal.
- **Small test set.** The evaluations are hand-written (27 + 15 questions) and only show that the
  system works, not how it does in general.
- **LLM slips.** The lite model once wrote "Pradhan *Mentri*" for "Mantri"; output can vary between
  runs.
- **Single document, English only.**

See [IMPLEMENTATION_NOTE.md](IMPLEMENTATION_NOTE.md) for the design choices and next steps.
