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
├── requirements.txt           # Pinned open-source dependencies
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

### Windows (Anaconda / PowerShell)

```powershell
cd qa-system
conda create -n qa_env python=3.10 -y
conda activate qa_env
pip install -r requirements.txt
```

*(Optional smaller CPU-only PyTorch install: run `pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.)*

### Linux / macOS

```bash
cd qa-system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### 1. Run Unit Tests
```bash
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
- **Google Colab:** Upload or clone `qa-system/` in Colab, install `requirements.txt`, and run `!python training/train.py`. The script automatically detects CUDA GPUs and uses FP16 without code changes.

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

- Record a short question in English or Hindi from the **Voice Chat** panel. Chrome will ask for microphone permission; the project installs mic recording support from requirements.txt.
- Speech recognition runs locally with the compact Whisper Tiny model. For Hindi speech, the transcript is translated to English locally so the document QA reader can search English documents.
- Choose English or Hindi for the assistant reply. Hindi text questions are translated locally before document search, and English answers are translated locally when Hindi replies are selected. Use **Listen to answer** to hear replies with the browser's built-in speech voices.
- Previous questions and answers remain searchable in the session's **Chat History** section.

The first voice use downloads the speech model from Hugging Face. Choosing Hindi may also download local translation models on first use. Microphone recording requires the pinned streamlit-mic-recorder package from requirements.txt and a supported browser. If the mic is unavailable, install dependencies with `python -m pip install -r requirements.txt` and restart Streamlit. Speech playback uses the browser. No cloud speech API is used.
### Run the Project in Chrome on Windows

Install Python 3.10+, then open PowerShell in this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit opens the local app in your browser; if it does not, visit **http://localhost:8501** in Chrome. Keep PowerShell open while using the app. Microphone access is provided by `streamlit-mic-recorder`; allow Chrome microphone permission. On first use, Whisper and Hindi translation models download from Hugging Face. Fine-tuned QA weights are omitted because they exceed GitHub's file-size limit; the app uses the documented base model fallback until you train a local model with `python training/train.py`.

