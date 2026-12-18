# RAG Answer Quality Lab

This project tests whether a retrieval-augmented generation (RAG) system can find relevant documents and answer questions using evidence from them. The Streamlit interface and CLI use local retrieval and Groq answer generation with citations. The evaluation harness measures retrieval, answer faithfulness, refusal accuracy and latency across five retrieval configurations.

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

## Launch the Streamlit app

From the repository root, run the following command and open [the local app](http://127.0.0.1:8501). Use Ctrl+C in the terminal to stop a foreground server.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

[app.py](app.py) provides three tabs. The [Streamlit configuration](.streamlit/config.toml) binds the server to the local machine.

- **Ask Questions** lets you type a question or choose an example and select the number of passages. **Preview passages** uses the local index and encoder without sending a question to Groq. **Generate answer** requires a configured API key and sends the question and passages to Groq. Expand a passage to inspect the filename, page, text and cosine similarity. Total elapsed time includes resource setup. The model and index are cached across reruns, and rebuilding the index refreshes the cache.
- **Evaluation Dashboard** opens the saved baseline. Select a development run or filter by category to update the metrics and question table. Hover over a metric's help icon for its denominator. A dash means no applicable scores. The Plotly comparison uses the saved experiment summary across all categories. Partial runs are labeled with their progress.
- **Failure Explorer** groups flagged questions by issue. Compare the reference and generated answers, expected and cited documents, judge explanation and ranked passages. Reconstructing passages requires the matching local index metadata. Without it, saved scores, answers and document IDs are still available.

[dashboard.py](src/dashboard.py) reads saved results and identifies missing sources, unsupported claims, refusal mistakes and processing errors. Browsing these tabs never calls Groq or starts an evaluation. Saved results can be viewed before building the index. The [interface tests](tests/test_app.py) exercise filtering, caching, generation with a simulated response, missing files and API failures. A local preview with the stored index ranked DOC006 first for a question comparing KMeans and MiniBatchKMeans.

## Ask a question from the CLI

Build the index once. To inspect the nearest passages locally without an API key, run this command.

```powershell
.\.venv\Scripts\python.exe -m src.rag_pipeline "What does the ordinary least squares example predict from a single feature?" --retrieve-only --top-k 3
```

For answers, set `GROQ_API_KEY` in the ignored `.env` and choose a free-tier `GENERATION_MODEL`. The default temperature is 0.0. Only the question and selected passages with document IDs and page numbers are sent to Groq with the system instructions. Keep sensitive information out of these inputs.

```powershell
.\.venv\Scripts\python.exe -m src.rag_pipeline "How could increasing alpha help a neural network with high variance?"
.\.venv\Scripts\python.exe -m src.rag_pipeline "How do the prediction goals of the single-feature OLS example and the synthetic logistic example differ?"
.\.venv\Scripts\python.exe -m src.rag_pipeline "What is the weather forecast for Mumbai tomorrow?"
```

- [retrieve](src/retriever.py) checks the saved model name and vector dimension, embeds the question with the same normalized encoder and returns the nearest `TOP_K` chunks (default 3). A score is cosine similarity, not a probability. Several chunks can come from one document. The model is cached within a Python process.
- [generate_answer](src/generator.py) prompts Groq to use only those passages. It returns the answer and distinct cited IDs in order of appearance. If the passages are insufficient, the requested response is “I could not find sufficient information in the documents.” with no sources. Citation validation checks membership in the retrieved set. It cannot establish that a passage supports every claim.
- [run_pipeline](src/rag_pipeline.py) returns a dictionary, printed as JSON by the CLI. It includes the question, answer, cited sources, ranked chunks with text, filenames, pages and scores, and separate retrieval and generation times in milliseconds. Retrieval includes index loading and the first model load. Generation includes the network call and citation checks. Retrieval-only mode omits generation fields.

Missing configuration, incomplete responses, invalid citations and API failures produce a nonzero CLI exit code. If the embedding model changes, rebuild the index before querying.

### Phase 3 checks

With the saved 44-vector index, the default three results put DOC001 first for Q001 and DOC014 first for Q025. Q031 returned both required documents (DOC002 and DOC001) in the first two positions. Q036 returned unrelated passages even though the corpus has no forecast. Nearest-neighbor search always ranks available text, so the generator must decide whether the context answers the question. These four development examples were checked without using the reserved test set.

[Pipeline tests](tests/test_rag_pipeline.py) use a small real FAISS index, controlled embeddings and simulated Groq HTTP responses. They check ranking, prompt contents, citations, refusals and error handling without an API key. These simulations do not measure live model behavior.

In a separate live Groq check, Q001 answered diabetes progression with [DOC001] and Q036 returned the exact refusal with no citations. Q025 and Q031 completed response validation, but the test script's direct Windows console print failed on a nonbreaking hyphen. Their wording could not be reviewed. The CLI prints ASCII-escaped JSON, which preserves Unicode when parsed. For direct Python printing in PowerShell, use `$env:PYTHONIOENCODING = "utf-8"` before starting Python.

## Run the development baseline

Build the index first. Configure `GROQ_API_KEY`, `GENERATION_MODEL` and `JUDGE_MODEL` in the ignored `.env`. The command below makes live Groq requests and replaces the baseline files. The offline test suite above uses simulated API responses.

```powershell
.\.venv\Scripts\python.exe -m evaluation.run_evaluation
```

The [runner](evaluation/run_evaluation.py) excludes all ten reserved IDs before any model call. It retrieves five chunks per development question and sends the first three to the generator and judge, regardless of the interactive CLI's `TOP_K`. Each request includes the question and context. The judge also receives the generated answer. Expected IDs and reference answers stay local.

The [question results](results/baseline_results.csv) record ranked IDs and scores in order, generated text, citations, claim counts, judge explanations, timings and stage attempts. Lists of IDs use semicolons. The [summary](results/baseline_summary.json) gives each metric's mean and denominator. Blank scores mean the metric was inapplicable or unavailable.

- [Hit@K](evaluation/metrics.py) counts a question as a hit when any expected document occurs in the first K chunks. Repeated documents retain their rank positions. Unanswerable questions are excluded. A comparison can score a hit with just one of its sources.
- The [faithfulness judge](evaluation/faithfulness.py) counts claims supported by the supplied passages. Python validates the JSON, checks counts against the unsupported claims and divides supported claims by total claims. The summary averages per-answer fractions. Exact refusals skip judging, and zero-claim answers receive no score.
- Refusal accuracy is the share of unanswerable questions with a completed generation that returned the exact refusal. An answerable refusal is visible in the status column.
- Retrieval time includes loading the index, embedding the question and searching. Generation time includes any generation retries and excludes judging and pacing between questions.

The runner spaces questions at least 6.2 seconds apart. It allows up to three attempts per stage for transient failures or invalid responses. A rate limit with a requested delay over 90 seconds is recorded as an error. A failed generation preserves the retrieval metrics. A judge failure preserves the answer. Neither failure inserts a zero faithfulness score. A success status means processing completed, even when a claim was unsupported.

### Verified development results

The live run used `openai/gpt-oss-20b` for generation and `openai/gpt-oss-120b` for judging. The models share a family, so their judgments may share biases.

| Metric | Result | Scope |
| --- | ---: | --- |
| Hit@1, Hit@3 and Hit@5 | 100% each | 26 of 26 answerable questions |
| Mean faithfulness | 94.31% | 24 scored answers |
| Refusal accuracy | 100% | 4 of 4 unanswerable questions |
| Mean retrieval time | 1,567.39 ms | All 30 questions, including startup |
| Mean generation time | 560.28 ms | 28 completed generations including refusals |

The first retrieval took 46,463.47 ms including model loading. The remaining 29 averaged 19.25 ms. Q013 and Q034 failed citation validation on all three attempts. They retain their retrieval scores and have no faithfulness score. Both expected documents appeared in the first three chunks for all four comparison questions, including Q034. No judge requests failed.

These measurements describe a small development set. The scores do not establish performance on unseen questions or the factual correctness of generated answers. A rerun can vary with the hosted models and network. The runner writes temporary files during each run so an interruption during evaluation leaves the previous completed results available.

## Compare retrieval settings

The [summary](results/experiment_summary.csv) marks each run with a `complete` flag. Partial averages cover different questions and should not be used to pick a winner. All 150 local retrieval checks finished. E01 retrieved at least one expected source for every answerable question, but missed a second required source in four cases. See the [failure analysis](results/failure_analysis.md) for the reviewed examples and current outcome. After the held-out run finishes, the runner updates the outcome and preserves the case reviews.

[The experiment runner](evaluation/run_experiments.py) reuses the 30 development questions and the baseline generator, judge, temperature, prompt and embedding model. It compares the following settings. E05 and E02 are identical and share the original baseline CSV.

| Run | Top K | Characters | Overlap | Chunks in index |
| --- | ---: | ---: | ---: | ---: |
| E01 | 1 | 500 | 100 | 44 |
| E02 / E05 | 3 | 500 | 100 | 44 |
| E03 | 5 | 500 | 100 | 44 |
| E04 | 3 | 300 | 60 | 71 |
| E06 | 3 | 1,000 | 200 | 30 |

Start with the baseline index and results above. The first command prepares separate 300- and 1,000-character indexes and checks retrieval locally. The second command also runs missing live evaluations and resumes from saved rows.

```powershell
.\.venv\Scripts\python.exe -m evaluation.run_experiments --retrieve-only
.\.venv\Scripts\python.exe -m evaluation.run_experiments
```

The live run sends the question, the first K passages with source IDs and pages, grounding instructions and generated answer to Groq. If a persistent rate limit stops the run, wait for quota to recover and repeat the command. Keep [the experiment files](results/experiments/) together. A fingerprint guards against mixing different inputs. For a new study, archive that directory and the summary first. Preserve the original held-out assessment separately.

The [retrieval table](results/experiments/retrieval.csv) records exactly which chunks entered each context. The detailed evaluation CSVs retain five ranks for diagnostics. Only the first K ranks reach either model.

Select on the development set by counting answerable questions that received a faithfulness score of 1 and cited every expected document. This rewards coverage as well as support. It cannot establish completeness of the answer. Break ties by higher refusal accuracy, then higher mean faithfulness, then lower mean latency. Save the selection before running the ten reserved questions with that configuration alone. Latency combines retrieval and successful generation, including startup where applicable, and excludes judging. The app's default index and settings remain unchanged.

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
