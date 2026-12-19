"""Streamlit interface for local retrieval, grounded answers and saved evaluations."""

from time import perf_counter

import pandas as pd
import plotly.express as px
import streamlit as st

from scripts.build_index import ensure_index
from src import config, dashboard
from src.embeddings import load_model
from src.rag_pipeline import run_pipeline
from src.vector_store import load_index


st.set_page_config(page_title="RAG Answer Quality Lab", page_icon=":material/science:", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=1)
def resources(directory, model_name, file_versions):
    # Both file versions are cache keys so an index rebuild refreshes the pair.
    index, metadata = load_index(directory)
    return index, metadata, load_model(model_name)


def show_passages(chunks, sources):
    for rank, chunk in enumerate(chunks, 1):
        doc = chunk["document_id"]
        label = (f"{rank}. {doc} · {chunk['document_name']} · p. {chunk['page_number']} "
                 f"· similarity {chunk['similarity_score']:.3f}")
        with st.expander(label, icon=":material/format_quote:" if doc in sources else ":material/article:"):
            st.caption(chunk["chunk_id"])
            st.text(chunk["text"])


def fill_question(example):
    st.session_state.question = example
    st.session_state.pop("response", None)


def ask():
    with st.container(border=True):
        st.subheader("Ask the collection")
        question = st.text_area("Question", placeholder="How does increasing alpha affect overfitting?",
                                height=100, key="question")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            options = sorted({1, 2, 3, 4, 5, config.TOP_K})
            k = st.selectbox("Top K · passages", options, index=options.index(config.TOP_K), width=170)
            generate = st.button("Generate answer", type="primary", icon=":material/auto_awesome:")
            preview = st.button("Preview passages", icon=":material/search:")
        st.caption("Generate sends the question and selected passages to Groq. Preview runs locally.")
    if not question.strip():
        st.markdown("**Try a question**")
        with st.container(horizontal=True):
            for example in ("What is overfitting?", "How does PCA differ from LDA?",
                            "Why use nested cross-validation?"):
                st.button(example, on_click=fill_question, args=(example,))
    if generate or preview:
        st.session_state.pop("response", None)
        if not question.strip():
            st.warning("Enter a question first.")
            return
        try:
            start = perf_counter()
            with st.spinner("Preparing search… The first request may download the model and index the documents."):
                versions = ensure_index(config.INDEX_DIR)
                cached = resources(config.INDEX_DIR, config.EMBEDDING_MODEL, versions)
            with st.spinner("Searching the documents…" if preview else "Searching and generating an answer…"):
                result = run_pipeline(question, k, retrieve_only=preview, resources=cached)
            result["elapsed_ms"] = (perf_counter() - start) * 1000
            st.session_state.response = (question, k, result)
        except FileNotFoundError:
            st.error("Search setup failed. Check that the document registry and source files are available.")
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))
        except (KeyError, OSError, TypeError, ImportError):
            st.error("Could not prepare search. Check the model download and storage access, then retry.")
    saved = st.session_state.get("response")
    if not saved or saved[:2] != (question, k):
        return
    result = saved[2]
    sources = result.get("sources", [])
    if "answer" in result:
        st.subheader("Answer")
        st.text(result["answer"])
        st.write("**Cited sources**", ", ".join(sources) or "None")
    times = f"Total {result['elapsed_ms']:,.0f} ms · Retrieval {result['retrieval_time_ms']:,.0f} ms"
    if "generation_time_ms" in result:
        times += f" · Generation {result['generation_time_ms']:,.0f} ms"
    st.caption(times)
    st.subheader("Retrieved passages")
    show_passages(result["retrieved_chunks"], sources)


def format_score(value):
    return "—" if pd.isna(value) else f"{value:.1%}"


def comparison(summary):
    st.subheader("Experiment comparison")
    if summary.empty:
        st.info("No experiment summary is available yet.")
        return
    if (summary["progress"] == "Partial").any():
        st.warning("Partial runs cover different questions. Compare settings after all runs finish.")
    data = summary.copy()
    data["Run"] = data.apply(lambda r: f"{r.experiment} · {r.questions}/30", axis=1)
    data = data.rename(columns={"hit_at_k": "Hit@K", "faithfulness": "Faithfulness"})
    fig = px.bar(data, x="Run", y=["Hit@K", "Faithfulness"], barmode="group",
                 color_discrete_sequence=["#087669", "#6875CE"], text_auto=".1%",
                 hover_data=["top_k", "chunk_size", "progress", "scored"])
    fig.update_layout(height=335, margin=dict(t=45, b=10, l=12, r=12),
                      legend=dict(orientation="h", y=1.18, title_text=""),
                      xaxis_title=None, yaxis_title=None, yaxis_tickformat=".0%", yaxis_range=[0, 1.12])
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Each label shows completed development cases. E05 shares the E02 baseline.")


def evaluation(frame, k):
    category = st.selectbox("Question category", ["All categories", *sorted(frame.category.unique())])
    if category != "All categories":
        frame = frame[frame.category == category]
    st.caption(f"{len(frame)} questions · Metrics exclude unavailable scores. Latencies include model startup when recorded.")
    for column, (label, key) in zip(st.columns(5), [
        (f"Hit rate @{k}", f"hit_at_{k}"), ("Faithfulness", "faithfulness"),
        ("Refusal accuracy", "refusal_accuracy"), ("Retrieval", "retrieval_time_ms"),
        ("Generation", "generation_time_ms"),
    ]):
        values = frame[key].dropna()
        value = format_score(values.mean())
        if key.endswith("_ms") and len(values):
            value = f"{values.mean():,.0f} ms"
        column.metric(label, value, border=True, help=f"{len(values)} applicable questions")
    columns = {"question_id": "ID", "question": "Question", "category": "Category",
               "status": "Status", f"hit_at_{k}": f"Hit@{k}", "faithfulness": "Faithfulness",
               "retrieval_time_ms": "Retrieval (ms)", "generation_time_ms": "Generation (ms)"}
    st.dataframe(frame[list(columns)].rename(columns=columns), hide_index=True,
                 column_config={"Question": st.column_config.TextColumn(width="large")},
                 height=320, width="stretch")


def failures(frame, k, size, overlap):
    flagged = frame[frame.issues.map(bool)]
    if flagged.empty:
        st.success("No flagged questions in this run.")
        return
    issues = sorted({issue for group in flagged.issues for issue in group})
    issue = st.selectbox("Failure category", ["All issues", *issues])
    if issue != "All issues":
        flagged = flagged[flagged.issues.map(lambda group: issue in group)]
    labels = dict(zip(flagged.question_id, flagged.question))
    qid = st.selectbox("Flagged question", list(labels), format_func=lambda q: f"{q} · {labels[q]}")
    row = flagged[flagged.question_id == qid].iloc[0]
    st.warning(" · ".join(row.issues))
    left, right = st.columns(2, border=True)
    left.markdown("**Reference answer**")
    left.text(row.reference_answer or "Expected a refusal.")
    left.caption(f"Expected sources · {row.expected_doc_ids or 'None'}")
    right.markdown("**Generated answer**")
    right.text(row.answer or row.error or "Unavailable")
    right.caption(f"Cited sources · {row.sources or 'None'}")
    st.subheader("Judge assessment")
    st.write(f"Faithfulness **{format_score(row.faithfulness)}**")
    st.text(row.judge_reason or row.error or "No verifiable claims to judge.")
    if row.unsupported_claims and row.unsupported_claims != "[]":
        st.caption("Unsupported claims")
        st.text(row.unsupported_claims)
    st.subheader("Retrieved context")
    st.caption("Ranked documents · " + " → ".join(row.ranked_doc_ids.split(";")[:k]))
    try:
        show_passages(dashboard.passages(row, k, size, overlap), row.sources.split(";"))
    except (OSError, ValueError, KeyError, TypeError):
        st.info("Matching passage metadata is unavailable. The saved document IDs are shown above.")


def saved_view(runs, explorer=False):
    if not runs:
        st.info("No saved evaluations found. Add results/baseline_results.csv to view this section.")
        return
    choice = st.selectbox("Saved run", list(runs), key="failure_run" if explorer else "evaluation_run")
    path, k, size, overlap = runs[choice]
    try:
        frame = dashboard.questions(path, k)
    except (OSError, ValueError, KeyError, TypeError):
        st.warning(f"Could not read {path.name}. Check that the saved evaluation is complete.")
        return
    if explorer:
        failures(frame, k, size, overlap)
    else:
        evaluation(frame, k)


with st.container(horizontal_alignment="center"), st.container(width=1180):
    st.title("RAG Answer Quality Lab")
    st.caption("Ask questions about machine learning, inspect the evidence and review saved evaluations.")
    ask_tab, scores_tab, failures_tab = st.tabs([
        ":material/forum: Ask Questions", ":material/monitoring: Evaluation Dashboard",
        ":material/troubleshoot: Failure Explorer",
    ])
    with ask_tab:
        ask()
    try:
        summary = dashboard.experiments()
        runs = dashboard.saved_runs(summary)
    except (OSError, ValueError, TypeError, KeyError):
        summary = pd.DataFrame()
        runs = dashboard.saved_runs(summary)
    with scores_tab:
        saved_view(runs)
        comparison(summary)
    with failures_tab:
        saved_view(runs, explorer=True)
