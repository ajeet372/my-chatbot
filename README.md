# Automatic Question Answering System over User Documents

A local, CPU-friendly **Extractive Question Answering (QA)** web application built with Python, Hugging Face Transformers, Sentence-Transformers, and Streamlit. Users upload PDF or TXT documents, ask natural-language questions, and receive extracted answers with a confidence score, source file/page citation, highlighted source passage, and top-3 alternative answers — **with zero external API keys or paid cloud inference**.

---

## Key Features

- **100% Local & Free:** Runs offline on a CPU-only laptop after downloading open-source base weights from Hugging Face Hub.
- **PDF & TXT Ingestion:** Multi-page PDF parsing (`pdfplumber`), empty/scanned page handling, encoding fallbacks (`utf-8`, `cp1252`, `latin-1`), hyphenation repair, and header/footer noise removal.
- **Three Interchangeable Retrievers:**
  - `TF-IDF` + Cosine Similarity (sparse baseline)
  - `BM25` (`BM25Okapi` probabilistic keyword ranking)
  - `Dense` (`all-MiniLM-L6-v2` semantic bi-encoder on CPU with in-memory + disk embedding cache)
- **Fine-Tuned Neural Reader:** `distilbert-base-uncased` fine-tuned locally on an 8,000-sample subset of SQuAD v1.1 (`max_length=256`, `doc_stride=128`).
- **Two-Stage Ranking & Abstention:** Ranks spans by `normalized_retriever_score * reader_confidence`, returns Top-3 alternatives, and outputs `"No answer found"` below a configurable confidence threshold.
- **Interactive Streamlit UI:** File uploaders, sidebar controls, confidence progress bar, `<mark>`-highlighted answer spans, and in-session question history.

---

## System Architecture

```text
PDF / TXT Upload
       │
       ▼
src/loader.py       ──► Extract text + metadata (filename, page)
       │
       ▼
src/chunker.py      ──► Clean text (hyphenation, noise) + 200-word chunks (50-word overlap)
       │
       ▼
src/retriever.py    ──► TF-IDF / BM25 / Dense (all-MiniLM-L6-v2) picks Top-K chunks
       │
       ▼
src/reader.py       ──► Fine-tuned DistilBERT extracts span + softmax confidence
       │
       ▼
src/pipeline.py     ──► Combined ranking (retriever × reader) + threshold abstention
       │
       ▼
app.py (Streamlit)  ──► Answer, confidence bar, source citation, highlighted chunk, history
```

---

## Folder Structure

```text
qa-system/
├── app.py                     # Streamlit web application
├── requirements.txt           # Pinned app runtime dependencies
├── requirements-training.txt  # Optional fine-tuning/evaluation dependencies
├── README.md                  # Project documentation
├── data/
│   ├── raw/                   # Sample PDF/TXT files for testing
│   ├── squad_subset/          # Cached SQuAD v1.1 train/val subsets
│   └── eval/                  # Custom evaluation Q&A JSON (custom_questions.json)
├── src/
│   ├── config.py              # Central paths, hyperparameters, logging setup
│   ├── loader.py              # PDF & TXT text extraction
│   ├── chunker.py             # Text cleaning & overlapping word chunking
│   ├── retriever.py           # TF-IDF, BM25, and Dense retrievers
│   ├── reader.py              # Fine-tuned DistilBERT extractive reader
│   ├── pipeline.py            # Retriever + Reader orchestration & scoring
│   └── evaluate.py            # SQuAD EM/F1, Recall@K, and matplotlib plots
├── training/
│   ├── prepare_data.py        # SQuAD v1.1 subset & offset-mapping tokenization
│   └── train.py               # CPU/Colab-compatible Trainer fine-tuning script
├── models/
│   └── qa-finetuned/          # Saved fine-tuned DistilBERT weights & tokenizer
├── tests/                     # Pytest unit tests
├── notebooks/                 # Scratch/experiment notebooks
└── report/                    # Evaluation CSVs, charts, report outline & viva Q&A
```

---

## Setup Instructions

### Windows (PowerShell)

```powershell
git clone https://github.com/ajeet372/my-chatbot.git
cd my-chatbot
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open **http://localhost:8501** in Chrome. Keep PowerShell open while using the app. On first start, the app downloads its open-source QA and embedding models, so the laptop needs internet access and enough free disk space.

### Linux / macOS

```bash
cd my-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

---

## Run the app from GitHub

The GitHub page contains the project's source code; it does not itself run a Python app. To use the app from another laptop, follow the Windows setup above. To get a shareable website link, deploy the repo to [Streamlit Community Cloud](https://share.streamlit.io/):

1. Sign in with the GitHub account that owns or has admin access to this repo.
2. Choose **Create app**, then select repository `ajeet372/my-chatbot`, branch `main`, and entrypoint `app.py`.
3. In **Advanced settings**, choose **Python 3.11**, then deploy. Streamlit will provide a public `*.streamlit.app` link that can be opened on other laptops.

The first deployment may take several minutes because it installs Python packages and downloads the QA/embedding models. Community Cloud has limited CPU and memory, so performance can be slower than running locally.

For fine-tuning, evaluation datasets, and local tests, install the optional extra dependencies with `python -m pip install -r requirements-training.txt`.

## Usage

### 1. Run Unit Tests
```bash
python -m pip install -r requirements-training.txt
pytest -v tests/
```

### 2. Fine-Tune the Reader Model (SQuAD v1.1 Subset)
- **Quick smoke test (500 train / 100 val, 1 epoch):**
  ```bash
  python training/train.py --quick
  ```
- **Full subset training (8,000 train / 1,000 val, 2 epochs):**
  ```bash
  python training/train.py
  ```
- **Resume an interrupted training run:**
  ```bash
  python training/train.py --resume
  ```
- **Google Colab:** Upload or clone `my-chatbot/` in Colab, install `requirements-training.txt`, and run `!python training/train.py`. The script automatically detects CUDA GPUs and uses FP16 without code changes.

### 3. CLI Pipeline Test
```bash
python test_phase4.py
python test_phase4.py --retriever dense --top-k 4
python test_phase4.py --question "How many parameters does DistilBERT have?"
```

### 4. Run Evaluation & Generate Charts
```bash
# Fast preview (100 SQuAD val samples + custom retriever & pipeline eval):
python src/evaluate.py --quick

# Full evaluation (1,000 SQuAD val samples):
python src/evaluate.py
```
Outputs CSV tables and PNG bar charts into `report/`.

## Voice Chat and Languages

- Open **Chat** for a separate conversation screen with searchable chat threads, follow-up context, and answers that stream in as text.
- Upload several PDF/TXT files together from **Home**; retrieval searches across all indexed files and shows the source filename and PDF page citation for each answer.
- Tap the microphone button or **Ask by voice** to record a question. Choose automatic English/Hindi detection or set the spoken language. Chrome will ask for microphone permission; mic support installs from requirements.txt.
- Speech recognition runs locally with the compact Whisper Tiny model. Hindi transcripts are translated locally so the document QA reader can search English documents.
- Choose English or Hindi for the assistant reply. Hindi text questions are translated locally before document search, and English answers are translated locally when Hindi replies are selected. Use **Listen to answer** to hear replies with the browser's built-in speech voices.
- The animated CSS assistant avatar changes its mouth and eye motion while a reply streams. Conversation memory and searchable chat threads are kept for the current app session.

The reply language option is in the microphone settings on Home. The first voice use downloads the speech model from Hugging Face. Choosing Hindi may also download local translation models on first use. Microphone recording requires the pinned `streamlit-mic-recorder` package and a supported browser. Speech playback uses the browser; no cloud speech API is used.

## Evaluation

Run `python src/evaluate.py --quick` to generate local comparison tables and charts under `report/`.

