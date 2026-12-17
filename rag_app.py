"""
Multi-PDF RAG-Fusion application (LangChain + Streamlit + OpenAI + FAISS).

RAG technique:
    Multi-query Fusion RAG using Reciprocal Rank Fusion (RRF).

Run:
    pip install -r requirements.txt
    export OPENAI_API_KEY="your-openai-api-key"
    streamlit run rag_app.py
"""

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import List, Tuple

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Page setup and API key
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Multi-PDF RAG-Fusion Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Multi-PDF RAG-Fusion Assistant")
st.caption(
    "Search across multiple PDFs using multi-query retrieval and "
    "Reciprocal Rank Fusion (RRF), with file and page citations."
)


def get_api_key() -> str:
    """Read the OpenAI key from the environment, then Streamlit secrets."""
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("OPENAI_API_KEY", "")).strip()
    except Exception:
        return ""


api_key = get_api_key()
if not api_key:
    st.error(
        "OPENAI_API_KEY is not configured. Set it as an environment variable "
        "before starting the application."
    )
    st.code('export OPENAI_API_KEY="your-openai-api-key"')
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar configuration
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Document indexing")
    chunk_size = st.number_input(
        "Chunk size (characters)",
        min_value=300,
        max_value=3000,
        value=1000,
        step=100,
    )
    overlap_limit = min(500, int(chunk_size) - 1)
    chunk_overlap = st.number_input(
        "Chunk overlap (characters)",
        min_value=0,
        max_value=overlap_limit,
        value=min(150, overlap_limit),
        step=25,
    )

    st.divider()
    st.header("RAG-Fusion retrieval")
    query_count = st.slider(
        "Total search queries (including original)",
        min_value=2,
        max_value=5,
        value=4,
    )
    retrieval_k = st.slider(
        "Chunks retrieved per query",
        min_value=3,
        max_value=12,
        value=6,
    )
    final_k = st.slider(
        "Final chunks after RRF",
        min_value=3,
        max_value=12,
        value=6,
    )
    rrf_constant = st.number_input(
        "RRF constant",
        min_value=1,
        max_value=100,
        value=60,
        step=1,
    )

    st.divider()
    model_name = st.selectbox(
        "OpenAI chat model",
        options=["gpt-4o-mini", "gpt-4o"],
        index=0,
    )
    st.caption(
        "Fusion runs several searches for each question. More queries can "
        "improve recall but may increase latency and embedding-search work."
    )


# ---------------------------------------------------------------------------
# Streamlit session state
# ---------------------------------------------------------------------------

DEFAULT_STATE = {
    "store": None,
    "indexed_signature": None,
    "indexed_files": [],
    "chunk_count": 0,
}

for state_key, default_value in DEFAULT_STATE.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = default_value


# ---------------------------------------------------------------------------
# PDF upload, extraction and chunking
# ---------------------------------------------------------------------------

uploaded_files = st.file_uploader(
    "Upload multiple PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="All uploaded PDFs are combined into one FAISS vector index.",
)


def get_upload_signature(files) -> str:
    """Hash filenames and file contents to detect changed uploads."""
    digest = hashlib.sha256()
    for uploaded_file in files:
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(uploaded_file.getvalue())
    return digest.hexdigest()


def load_and_split_pdfs(files, size: int, overlap: int):
    """Extract each PDF page and preserve filename and one-based page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(size),
        chunk_overlap=int(overlap),
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks = []
    processed_files = []
    errors = []

    for uploaded_file in files:
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                pdf_path = Path(temp_dir) / Path(uploaded_file.name).name
                pdf_path.write_bytes(uploaded_file.getvalue())
                pages = PyPDFLoader(str(pdf_path)).load()

            if not pages:
                errors.append(f"{uploaded_file.name}: no pages were extracted.")
                continue

            for page_doc in pages:
                zero_based_page = int(page_doc.metadata.get("page", 0))
                page_doc.metadata["page"] = zero_based_page + 1
                page_doc.metadata["source"] = uploaded_file.name
                page_doc.metadata["file_name"] = uploaded_file.name

            file_chunks = splitter.split_documents(pages)
            if not file_chunks:
                errors.append(
                    f"{uploaded_file.name}: no selectable text was found."
                )
                continue

            all_chunks.extend(file_chunks)
            processed_files.append(uploaded_file.name)

        except Exception as exc:
            errors.append(f"{uploaded_file.name}: {exc}")

    return all_chunks, processed_files, errors


# ---------------------------------------------------------------------------
# RAG-Fusion: generate query variants, retrieve, and merge with RRF
# ---------------------------------------------------------------------------

def generate_query_variations(
    question: str,
    llm: ChatOpenAI,
    total_queries: int,
) -> List[str]:
    """
    Generate alternate search phrasings.

    The original user question is always retained as the first query.
    """
    variations_needed = max(0, total_queries - 1)
    if variations_needed == 0:
        return [question]

    query_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You improve search recall for a document question-answering system.
Generate exactly {count} alternative search queries for the user's question.
Each query should express the same information need using different wording,
terms, or a useful sub-question. Do not answer the question.
Return only the queries, one per line, with no numbering or commentary.""",
            ),
            ("human", "{question}"),
        ]
    )

    response = (query_prompt | llm).invoke(
        {"question": question, "count": variations_needed}
    )

    raw_lines = str(response.content).splitlines()
    queries = [question]
    seen = {question.strip().casefold()}

    for line in raw_lines:
        candidate = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        candidate = candidate.strip('"\'` ')
        if not candidate:
            continue

        normalized = candidate.casefold()
        if normalized not in seen:
            seen.add(normalized)
            queries.append(candidate)

        if len(queries) >= total_queries:
            break

    # If the model returns fewer unique queries than requested, use the
    # original question only once rather than inventing additional variants.
    return queries


def document_identity(document: Document) -> Tuple[str, str, str]:
    """
    Stable identity for deduplication across search result lists.
    Includes source, page and chunk text so distinct chunks on one page remain.
    """
    source = str(
        document.metadata.get(
            "file_name",
            document.metadata.get("source", "unknown"),
        )
    )
    page = str(document.metadata.get("page", "unknown"))
    return source, page, document.page_content


def reciprocal_rank_fusion(
    ranked_result_lists: List[List[Document]],
    rrf_k: int = 60,
) -> List[Tuple[Document, float]]:
    """
    Merge ranked retrieval lists using Reciprocal Rank Fusion.

    RRF score = sum(1 / (rank + rrf_k)); rank is one-based.
    A chunk appearing near the top across multiple query searches receives
    a stronger combined score.
    """
    scores = {}
    documents = {}

    for result_list in ranked_result_lists:
        for rank, document in enumerate(result_list, start=1):
            identity = document_identity(document)
            scores[identity] = scores.get(identity, 0.0) + (
                1.0 / (rrf_k + rank)
            )
            documents[identity] = document

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    return [(documents[identity], score) for identity, score in ranked]


def fusion_retrieve(
    question: str,
    store: FAISS,
    llm: ChatOpenAI,
    total_queries: int,
    per_query_k: int,
    final_result_k: int,
    rrf_k: int,
):
    """Run multi-query retrieval and return the RRF-ranked unique chunks."""
    queries = generate_query_variations(
        question=question,
        llm=llm,
        total_queries=total_queries,
    )

    ranked_lists = []
    for search_query in queries:
        # Each query searches the same shared FAISS index.
        results = store.similarity_search(
            search_query,
            k=int(per_query_k),
        )
        ranked_lists.append(results)

    fused_results = reciprocal_rank_fusion(
        ranked_lists,
        rrf_k=int(rrf_k),
    )

    final_documents = [doc for doc, _score in fused_results[:final_result_k]]
    return queries, final_documents, fused_results


# ---------------------------------------------------------------------------
# Build one shared FAISS index for all uploaded PDFs
# ---------------------------------------------------------------------------

if uploaded_files:
    upload_signature = get_upload_signature(uploaded_files)
    index_signature = (
        f"{upload_signature}:{int(chunk_size)}:{int(chunk_overlap)}"
    )

    if st.session_state.indexed_signature != index_signature:
        with st.spinner(
            "Extracting PDFs, creating chunks, generating embeddings, "
            "and building the shared FAISS index..."
        ):
            chunks, processed_files, errors = load_and_split_pdfs(
                uploaded_files,
                int(chunk_size),
                int(chunk_overlap),
            )

            for error in errors:
                st.warning(f"Could not process {error}")

            if not chunks:
                st.session_state.store = None
                st.session_state.indexed_signature = None
                st.session_state.indexed_files = []
                st.session_state.chunk_count = 0
                st.error(
                    "No readable text chunks were created. Check the PDFs "
                    "and try again."
                )
            else:
                try:
                    embeddings = OpenAIEmbeddings(
                        model="text-embedding-3-small",
                        api_key=api_key,
                    )
                    st.session_state.store = FAISS.from_documents(
                        chunks,
                        embeddings,
                    )
                    st.session_state.indexed_signature = index_signature
                    st.session_state.indexed_files = processed_files
                    st.session_state.chunk_count = len(chunks)
                    st.success(
                        f"Indexed {len(chunks)} chunks from "
                        f"{len(processed_files)} PDF document(s)."
                    )
                except Exception as exc:
                    st.session_state.store = None
                    st.session_state.indexed_signature = None
                    st.session_state.indexed_files = []
                    st.session_state.chunk_count = 0
                    st.error(f"FAISS index creation failed: {exc}")

elif st.session_state.store is not None:
    # Avoid retaining an old index after the user removes all uploaded files.
    st.session_state.store = None
    st.session_state.indexed_signature = None
    st.session_state.indexed_files = []
    st.session_state.chunk_count = 0


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------

if st.session_state.store is not None:
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("PDF documents", len(st.session_state.indexed_files))
    metric_col2.metric("Indexed chunks", st.session_state.chunk_count)

    with st.expander("Documents in this index", expanded=False):
        for file_name in st.session_state.indexed_files:
            st.write(f"📄 {file_name}")

    st.divider()
    st.subheader("Ask your documents")

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What is the leave policy for new joiners?",
    )

    if st.button(
        "Search and generate answer",
        type="primary",
        disabled=not question.strip(),
    ):
        try:
            llm = ChatOpenAI(
                model=model_name,
                temperature=0,
                api_key=api_key,
            )

            with st.spinner(
                "Generating query variations, searching FAISS, "
                "fusing results, and generating your answer..."
            ):
                search_queries, retrieved_docs, fused_results = fusion_retrieve(
                    question=question,
                    store=st.session_state.store,
                    llm=llm,
                    total_queries=int(query_count),
                    per_query_k=int(retrieval_k),
                    final_result_k=int(final_k),
                    rrf_k=int(rrf_constant),
                )

                if not retrieved_docs:
                    st.warning(
                        "No relevant content was found in the uploaded PDFs."
                    )
                else:
                    context_parts = []

                    for index, document in enumerate(retrieved_docs, start=1):
                        file_name = document.metadata.get(
                            "file_name",
                            document.metadata.get("source", "Unknown file"),
                        )
                        page_number = document.metadata.get("page", "Unknown")
                        context_parts.append(
                            f"[Source {index}: {file_name}, page {page_number}]\n"
                            f"{document.page_content}"
                        )

                    context = "\n\n---\n\n".join(context_parts)

                    answer_prompt = ChatPromptTemplate.from_messages(
                        [
                            (
                                "system",
                                """You are a careful multi-document question-answering assistant.

Use ONLY the supplied document excerpts to answer. Do not use outside knowledge.
If the excerpts do not contain enough evidence, clearly say:
"I don't know from the provided documents."

Cite supporting statements with the exact filename and page number from
the source labels, for example [handbook.pdf, page 7].

If the supplied documents disagree, do NOT silently choose one.
Explain that the documents conflict, describe each different position,
and cite each position separately.

Do not invent facts, sources, page numbers, or citations.""",
                            ),
                            (
                                "human",
                                "Question:\n{question}\n\n"
                                "Retrieved evidence:\n{context}\n\n"
                                "Answer:",
                            ),
                        ]
                    )

                    response = (answer_prompt | llm).invoke(
                        {
                            "question": question,
                            "context": context,
                        }
                    )

            if retrieved_docs:
                st.markdown("### Answer")
                st.markdown(response.content)

                st.markdown("### Sources")
                unique_sources = set()
                for document in retrieved_docs:
                    file_name = document.metadata.get(
                        "file_name",
                        document.metadata.get("source", "Unknown file"),
                    )
                    page_number = document.metadata.get("page", "Unknown")
                    source_key = (file_name, page_number)

                    if source_key not in unique_sources:
                        unique_sources.add(source_key)
                        st.caption(f"📄 {file_name} — page {page_number}")

                with st.expander("View Fusion RAG search details"):
                    st.markdown("**Generated search queries**")
                    for index, search_query in enumerate(search_queries, start=1):
                        st.write(f"{index}. {search_query}")

                    st.markdown("**Final RRF-ranked chunks**")
                    for index, (document, score) in enumerate(
                        fused_results[:final_k],
                        start=1,
                    ):
                        file_name = document.metadata.get(
                            "file_name",
                            document.metadata.get("source", "Unknown file"),
                        )
                        page_number = document.metadata.get("page", "Unknown")
                        st.caption(
                            f"Rank {index} · RRF score {score:.5f} · "
                            f"{file_name} · page {page_number}"
                        )
                        st.write(document.page_content)
                        st.divider()

        except Exception as exc:
            st.error(f"Unable to process the question: {exc}")

else:
    st.info("Upload one or more PDFs to build your shared document index.")


# ---------------------------------------------------------------------------
# Clear index
# ---------------------------------------------------------------------------

if st.session_state.store is not None:
    if st.button("Clear indexed documents"):
        st.session_state.store = None
        st.session_state.indexed_signature = None
        st.session_state.indexed_files = []
        st.session_state.chunk_count = 0
        st.rerun()


st.caption(
    "The FAISS index is held in Streamlit session state. It is not saved "
    "permanently after the session ends."
)
