# RAG Answer Quality Lab

This project will test whether a retrieval-augmented generation (RAG) system can find relevant documents and answer questions using evidence from them. Phase 2 builds a persistent local FAISS index from the registered documents. Question retrieval, generation and scoring have not been implemented.

## Run the offline checks

Use Python 3.11. From the repository root in Windows PowerShell, run the following commands. Skip the copy if you already have a local configuration.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests
```

On macOS or Linux, use `.venv/bin/python` and `cp -n .env.example .env`. Calling the interpreter directly avoids relying on the Windows Python launcher or shell activation.

No API key or model download is needed for the checks. Keep credentials in the ignored `.env` file. The [configuration template](.env.example) sets separate generation and judge models from [Groq's free plan](https://console.groq.com/docs/rate-limits). Verify availability before inference. Both models belong to the same family and may share biases.

## Build the local index

Run from the project root after installation. The first run needs access to Hugging Face unless the model is already cached. The build runs on CPU without a Groq key. It reads only the registry and source documents, keeping questions and reference answers out of the index.

```powershell
.\.venv\Scripts\python.exe -m scripts.build_index
```

With the model cached, set `$env:HF_HUB_OFFLINE = "1"` before the command to work offline. A message about using a cached commit is expected. Rebuild after changing documents, the embedding model or chunk settings. Each successful build replaces the files in the Git-ignored `storage/vector_index/` directory.

| Module | Responsibility |
| --- | --- |
| [config](src/config.py) | Resolve repository paths and read settings from the environment and local `.env`. |
| [document_loader](src/document_loader.py) | Read the registry in order. Extract UTF-8 text or selectable PDF text with PyMuPDF and collapse whitespace. |
| [text_splitter](src/text_splitter.py) | Split each page into windows of up to 500 characters, sharing 100 characters to preserve context across boundaries. Assign stable per-document chunk numbers. |
| [embeddings](src/embeddings.py) | Encode each window as a unit-length vector with `sentence-transformers/all-MiniLM-L6-v2`. |
| [vector_store](src/vector_store.py) | Store vectors in FAISS IndexFlatIP and keep matching chunk records in row order. Check the file checksum, counts, dimensions and IDs on reload. |
| [build_index](scripts/build_index.py) | Run the build, reopen both files and compare every saved vector and chunk with the in-memory originals. |

An embedding represents a passage as numbers. Normalizing each vector to length one makes its inner product with another normalized vector equal their cosine similarity. The flat index stores the full vectors. Row `i` in `index.faiss` corresponds to `chunks[i]` in `metadata.json`, including the source ID, filename, one-based page, chunk ID and text. Use `load_index(INDEX_DIR)` from `src.vector_store` with `INDEX_DIR` from `src.config` to reopen both files without re-encoding.

Text files count as one page. Blank PDF pages are skipped without renumbering. Image-only PDFs require OCR outside this project. Missing, unreadable or entirely empty sources stop the build before writing files. Character windows can split words.

### Verified baseline

The offline CPU build produced **44 chunks from 22 text documents**, each with a 384-dimensional vector. All 44 vectors and their metadata matched after reload. The maximum window was 500 characters and adjacent windows within a page shared 100 characters. Removing the overlap reconstructed every cleaned source. PDF extraction was tested separately with a generated three-page PDF containing a blank middle page.

## Documents and questions

The [registry](data/document_registry.csv) maps DOC001 through DOC022 to short [text documents](data/documents), topics, versioned URLs and licenses. These are adapted introductions from [scikit-learn 1.6.1 examples](https://github.com/scikit-learn/scikit-learn/tree/1.6.1/examples). They cover classical machine learning, text features, neural networks and evaluation. Code, figures and some cross-references were omitted and formatting was simplified. Keep the [BSD 3-Clause notice](data/COPYING) with the excerpts. This notice applies to the source material.

The [question set](data/evaluation_dataset.csv) records which documents support each answer. For example, Q031 needs both the prediction target from DOC001 and the class labels from DOC002. Finding one source alone gives only part of the evidence. Questions without an answer in the collection have empty source and answer fields, even if outside knowledge could answer them.

| Category | Development | Held out | Total |
| --- | ---: | ---: | ---: |
| Factual | 15 | 5 | 20 |
| Conceptual | 7 | 3 | 10 |
| Comparison | 4 | 1 | 5 |
| Unanswerable | 4 | 1 | 5 |
| Total | 30 | 10 | 40 |

Use only the 30 questions absent from [test_question_ids.csv](data/test_question_ids.csv) for tuning. Reserve the listed IDs for a single final assessment after selecting settings. This reduces the risk of choosing settings that happen to work well on the test questions. Both splits share the same corpus.

## Verification

The reference answers and semicolon-separated source IDs were reviewed against the excerpts. [Dataset tests](tests/test_dataset.py) check file and title consistency, unique IDs, category counts, source coverage, empty fields for unanswerable items and the split. These checks cannot determine whether a passage supports a claim. The collection is small and draws on one publisher, so results will be specific to these materials.

The offline tests also cover extraction errors, chunk boundaries, source mapping and FAISS persistence using synthetic vectors. Run the build command above to verify real model embeddings. Private notes and generated indexes are ignored by Git.

On Windows, FAISS intermittently failed to initialize its native DLL during pytest's default file descriptor capture. [pytest.ini](pytest.ini) uses Python-level capture instead. Native library output may appear directly in the terminal.
