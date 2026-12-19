# RAG Answer Quality Lab

A local Python lab for asking questions about machine learning and checking the evidence behind each answer. It separates two questions that a single accuracy number can hide. **Did retrieval find the right source? Did the answer stay within the evidence?**

The baseline found an expected document first for **26 of 26 answerable questions**. Two generations still failed citation validation. The 24 answers that could be scored averaged **94.31% faithfulness**. These are development results from a small educational corpus.

[Quick start](#quick-start) · [Screenshots](#application) · [Results](#measured-results) · [Failure analysis](results/failure_analysis.md)

## Quick start

Use Git and **Python 3.11**. The saved dashboard and offline tests work without an API key, a model download or a generated index.

```sh
git clone https://github.com/AnubhavDataSci25/UrSpayce-AI-Labs-project.git
cd UrSpayce-AI-Labs-project
python -m venv .venv
```

Activate the environment in Windows PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

On Linux or macOS, use `python3.11` to create the environment if needed, then run the following.

```sh
source .venv/bin/activate
cp -n .env.example .env
```

Run these commands from the repository root with the environment active. If PowerShell blocks activation, replace `python` in each command with `.\.venv\Scripts\python.exe`.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q tests
python -m streamlit run app.py
```

Open [the local app](http://127.0.0.1:8501) and choose **Evaluation Dashboard** to inspect the saved results. Stop the server with Ctrl+C.

### Deploy on Streamlit Community Cloud

In [Community Cloud](https://share.streamlit.io/), choose `AnubhavDataSci25/UrSpayce-AI-Labs-project`, branch `main` and entry point `app.py`. Select **Python 3.11** in Advanced settings to use the pinned CPU-only PyTorch wheel on Linux. Streamlit manages the server address. Do not add a localhost binding to the repository configuration.

Paste the following top-level TOML entries into [Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) and replace the placeholder there. Keep the real key out of Git. Only generation requires the key. The app reads the other retrieval defaults from [config.py](src/config.py).

```toml
GROQ_API_KEY = "replace-with-your-key"
GENERATION_MODEL = "openai/gpt-oss-20b"
```

The first **Preview passages** or **Generate answer** request automatically builds the FAISS index if either file is missing. This requires access to Hugging Face on a fresh instance. Subsequent requests reuse the files and cached model. A restart that clears local storage will trigger a new build on demand. No FAISS binaries, model weights or `.env` file need to be uploaded.

Check the deployment with **Preview passages** and the question “How does PCA differ from LDA?” The first result should be DOC007. Public visitors can consume the configured Groq quota by generating answers. Restrict app access if needed.

### Build the index manually for the CLI

The first build downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face unless it is already cached. Indexing and query embeddings run on CPU. To use an existing cache offline, set `HF_HUB_OFFLINE=1` in the shell before starting Python.

```sh
python -m scripts.build_index
python -m src.rag_pipeline "How does PCA differ from LDA?" --retrieve-only --top-k 3
```

The baseline builds **44 normalized 384-dimensional vectors from 22 documents**. The build reloads the index and verifies the vectors and metadata. Rebuild after changing the documents, embedding model or chunk settings. The ignored `storage/vector_index/` directory contains the local index and metadata.

### Generate an answer

Set `GROQ_API_KEY` in your local `.env` and restart the app or use the CLI. Never commit the key. The [configuration template](.env.example) names the generator and judge separately. Check [Groq's free-tier limits](https://console.groq.com/docs/rate-limits) before running live requests.

```sh
python -m src.rag_pipeline "What does the ordinary least squares example predict from a single feature?"
```

The CLI prints JSON with the answer, cited IDs, ranked passages, similarity scores and timings. Generation sends the question, selected passages, document IDs, page numbers and instructions to Groq. Judging also sends the answer. Reference answers and expected source lists stay local. Use public or otherwise appropriate content for these requests.

## Application

**Ask Questions** lets you choose how many passages to retrieve, preview them locally and generate a cited answer. Expand a passage to see its filename, page and similarity score.

![The question form with Top K, Generate answer and Preview passages controls](screenshots/ask.png)

**Evaluation Dashboard** displays saved results by run and category. It shows the number of evaluated questions for each experiment. A dash means no applicable scores. Latency includes model startup when recorded.

<details>
<summary>View the evaluation dashboard</summary>

![Baseline metrics, question table and comparison chart for five retrieval configurations](screenshots/dashboard.png)

</details>

**Failure Explorer** compares generated and reference answers with retrieved evidence, citations and the judge's explanation. When metadata is absent it reconstructs the passages from the bundled documents using the saved chunk settings. Keep these documents in sync with the saved evaluations.

<details>
<summary>View a flagged answer and its supporting passage</summary>

![The judge flags an inference about unseen data in the nested cross-validation answer](screenshots/failure.png)

</details>

## Architecture and technology

```text
Registered PDF or text files → page extraction → overlapping character windows
                                               → MiniLM embeddings → FAISS
Question → normalized MiniLM vector → nearest passages → Groq → answer + citations
                                              │                     │
                                              └── evidence + answer ┘
                                                          ↓
Expected source IDs → retrieval metrics          Groq claim judgment
                              └───────────┬───────────────┘
                                      CSV and JSON → Streamlit
```

| Location | Responsibility |
| --- | --- |
| [data/](data/) | Source excerpts, registry, evaluation questions and reserved IDs |
| [src/](src/) | PyMuPDF and UTF-8 extraction, splitting, Sentence Transformers, NumPy, FAISS CPU, Groq, configuration with python-dotenv and saved-result readers |
| [scripts/build_index.py](scripts/build_index.py) | Build and verify local indexes |
| [evaluation/](evaluation/) | Retrieval metrics, judge validation, baseline and resumable comparisons |
| [app.py](app.py) | Streamlit interface with Pandas tables and Plotly charts |
| [results/](results/) | Recorded answers, scores, timings, experiment checkpoints and failure analysis |
| [tests/](tests/) | Pytest tests and Streamlit interface checks |

The default chunk size is 500 characters with 100 characters of overlap. Chunks stay within one page. Text files count as a single page. Empty PDF pages retain their position in the page numbering. The loader rejects unreadable or entirely empty files. Image-only PDFs need separate OCR.

FAISS uses `IndexFlatIP`. Unit-length document and question vectors make the inner product equal cosine similarity. The retriever returns the nearest chunks even for unrelated questions. The generator must decline when the evidence is insufficient. Citation checks reject missing or unknown source IDs.

## Dataset

The [registry](data/document_registry.csv) links 22 short [educational texts](data/documents/) to their source URLs and licenses. Topics include regression, clustering, neural networks, text features and model evaluation. Each [evaluation question](data/evaluation_dataset.csv) has an ID, category, expected source IDs and a reference answer. Multiple source IDs are separated by semicolons. Unanswerable questions have blank references and source lists.

| Category | Development | Held out | Total |
| --- | ---: | ---: | ---: |
| Factual | 15 | 5 | 20 |
| Conceptual | 7 | 3 | 10 |
| Comparison | 4 | 1 | 5 |
| Unanswerable | 4 | 1 | 5 |
| **Total** | **30** | **10** | **40** |

The [ten held-out IDs](data/test_question_ids.csv) are excluded from development. Both splits share the same documents.

## Measured results

### Development baseline

The [baseline CSV](results/baseline_results.csv) and [summary](results/baseline_summary.json) record a live run with `openai/gpt-oss-20b` generating answers and `openai/gpt-oss-120b` judging them at temperature 0. The generator and judge received the same three passages.

| Metric | Result | Denominator |
| --- | ---: | --- |
| Hit@1, Hit@3 and Hit@5 | 100% each | 26 answerable questions |
| Mean faithfulness | 94.31% | 24 scored answers |
| Refusal accuracy | 100% | 4 unanswerable questions |
| Mean retrieval time | 1,567.39 ms | 30 queries including startup |
| Mean generation time | 560.28 ms | 28 completed generations including refusals |

The first retrieval took 46,463.47 ms. The remaining 29 averaged 19.25 ms. Q013 and Q034 failed citation validation after three attempts. Both kept their retrieval scores and received no faithfulness score.

### Retrieval experiments

[Local retrieval checks](results/experiments/retrieval.csv) cover all 150 development cases. The [live comparison](results/experiment_summary.csv) contains **92 of 150** cases including the baseline. Groq's free-tier quota interrupted the run. The 58 remaining cases and ten held-out evaluations are pending. There is no selected winner or held-out score.

| Run | K | Size / overlap | Any expected source | All expected sources | Live cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| E01 | 1 | 500 / 100 | 26/26 | 22/26 | 16/30 |
| E02 / E05 | 3 | 500 / 100 | 26/26 | 26/26 | 30/30 |
| E03 | 5 | 500 / 100 | 26/26 | 26/26 | 16/30 |
| E04 | 3 | 300 / 60 | 26/26 | 26/26 | 15/30 |
| E06 | 3 | 1,000 / 200 | 25/26 | 25/26 | 15/30 |

E05 reuses E02. Partial averages cover different questions and cannot establish a winner. The [failure analysis](results/failure_analysis.md) reviews five cases. For example, Q009 retrieved the correct document first but the answer appeared in its second passage. Q022 gave the requested tree count and depth, then added unsupported details about training.

### How scores are calculated

- **Hit@K** counts any expected document among the first K chunks. Repeated chunks from one document occupy separate ranks. An additional coverage count checks whether all expected documents were present.
- **Faithfulness** is the fraction of verifiable claims supported by the supplied passages. Python validates the judge's JSON and computes the score. The summary averages per-answer scores. Refusals and zero-claim answers are unscored.
- **Refusal accuracy** measures exact refusals among unanswerable questions with a completed generation. API and validation failures have separate statuses. A missing score is never counted as zero.
- **Latency** covers retrieval and generation separately. Experiment latency combines both for completed generations, including any generation retries and excluding judging and pacing.

### Reproduce or resume

Use the original settings and baseline index to resume the saved study. The first command prepares any missing alternate indexes and checks local coverage. The second calls Groq for unfinished cases and writes checkpoints after each completed evaluation.

```sh
python -m evaluation.run_experiments --retrieve-only
python -m evaluation.run_experiments
```

The [runner](evaluation/run_experiments.py) keeps the model, prompt and temperature fixed. It selects the configuration with the most fully supported answers citing every expected document. Ties favor refusal accuracy, then mean faithfulness, then lower mean latency. It records the selection before evaluating the ten reserved questions. If quota runs out, repeat the same command after it replenishes.

For a **new baseline**, use a separate checkout or archive the existing results first. The following live command replaces the baseline files, which invalidates previous experiment checkpoints. Start a new comparison with an empty `results/experiments/` directory.

```sh
python -m evaluation.run_evaluation
```

## Testing and limitations

The offline suite tests extraction, empty documents, chunk boundaries, FAISS persistence, retrieval, citation validation, refusal handling, metrics, retries, checkpoints and Streamlit interactions. It uses controlled embeddings and simulated Groq responses. The index build and CLI preview exercise the real local model. On Windows, [pytest.ini](pytest.ini) uses Python-level capture to avoid an intermittent FAISS DLL initialization failure.

The corpus is small and drawn from one publisher. Character windows can split evidence, and similar wording can rank unrelated text highly. A valid citation can still accompany an unsupported claim. Faithfulness measures support in context and cannot establish factual correctness or completeness. The generator and judge share a model family, and their biases may overlap.

Future work includes independent human review of judge disagreements, a broader collection of permissively licensed texts, and testing whether sentence-aware boundaries preserve more evidence.

## License

The project code has no license grant. The document excerpts are adapted from [scikit-learn 1.6.1 examples](https://github.com/scikit-learn/scikit-learn/tree/1.6.1/examples). They retain their [BSD 3-Clause notice](data/COPYING). The excerpts omit code, figures and some cross-references and simplify the original formatting.
