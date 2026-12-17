# RAG Answer Quality Lab

This project will test whether a retrieval-augmented generation (RAG) system can find relevant documents and answer questions using evidence from them. Phase 1 provides the local environment, source texts and evaluation questions. Retrieval, generation and scoring have not been implemented.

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

`src/` and `evaluation/` are empty Python packages reserved for the application and evaluation code. `scripts/` and `results/` are empty. Private notes and generated indexes are ignored by Git.
