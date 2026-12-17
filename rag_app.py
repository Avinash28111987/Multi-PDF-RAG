"""
Multi-PDF RAG application for the Week 2 / Day 4 assignment.

Run:
    pip install -r requirements.txt
    export OPENAI_API_KEY="your-openai-api-key"
    streamlit run rag_app.py
"""

import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Streamlit page and configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Multi-PDF RAG Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Multi-PDF RAG Assistant")
st.caption(
    "Upload several PDFs, ask questions across all of them, and inspect the "
    "source file and page behind each answer."
)


def get_api_key() -> str:
    """Read the key from the environment, with Streamlit secrets as a fallback."""
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key:
        return key

    # Accessing st.secrets can raise an error when no secrets file is configured.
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


with st.sidebar:
    st.header("Index settings")

    chunk_size = st.number_input(
        "Chunk size",
        min_value=300,
        max_value=3000,
        value=1000,
        step=100,
    )

    # Overlap must always be smaller than chunk size.
    overlap_limit = min(500, int(chunk_size) - 1)
    chunk_overlap = st.number_input(
        "Chunk overlap",
        min_value=0,
        max_value=overlap_limit,
        value=min(150, overlap_limit),
        step=25,
    )

    top_k = st.slider(
        "Retrieved chunks",
        min_value=2,
        max_value=12,
        value=6,
    )

    model_name = st.selectbox(
        "Chat model",
        options=["gpt-4o-mini", "gpt-4o"],
        index=0,
    )

    st.caption(
        "If answers cite too many unrelated pages, reduce the chunk size or "
        "the number of retrieved chunks."
    )


# ---------------------------------------------------------------------------
# Session state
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
# PDF loading, metadata preservation, and chunking
# ---------------------------------------------------------------------------

uploaded_files = st.file_uploader(
    "Upload multiple PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Select multiple PDF files together to build one shared vector index.",
)


def get_upload_signature(files) -> str:
    """Hash file names and contents to avoid rebuilding an unchanged index."""
    digest = hashlib.sha256()

    for uploaded_file in files:
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(uploaded_file.getvalue())

    return digest.hexdigest()


def load_and_split_pdfs(files, size: int, overlap: int):
    """
    Load every uploaded PDF and split its pages into chunks.

    PyPDFLoader returns zero-based page metadata. This function converts it
    to human-readable one-based page numbers and preserves the original
    uploaded filename in each chunk's metadata.
    """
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
            # PyPDFLoader loads from a path. A temporary directory also works
            # reliably on platforms where an open NamedTemporaryFile cannot
            # be reopened by another process.
            with tempfile.TemporaryDirectory() as temp_dir:
                pdf_path = Path(temp_dir) / uploaded_file.name
                pdf_path.write_bytes(uploaded_file.getvalue())

                pages = PyPDFLoader(str(pdf_path)).load()

            if not pages:
                errors.append(f"{uploaded_file.name}: no pages were extracted.")
                continue

            for page_document in pages:
                zero_based_page = int(page_document.metadata.get("page", 0))
                human_page = zero_based_page + 1

                page_document.metadata["source"] = uploaded_file.name
                page_document.metadata["file_name"] = uploaded_file.name
                page_document.metadata["page"] = human_page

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
# Build one FAISS vector database from all uploaded PDFs
# ---------------------------------------------------------------------------

if uploaded_files:
    upload_signature = get_upload_signature(uploaded_files)
    index_signature = (
        f"{upload_signature}:{int(chunk_size)}:{int(chunk_overlap)}"
    )

    if st.session_state.indexed_signature != index_signature:
        with st.spinner(
            "Loading PDFs, splitting text, creating embeddings, and building "
            "the shared FAISS index..."
        ):
            chunks, processed_files, errors = load_and_split_pdfs(
                uploaded_files,
                chunk_size,
                chunk_overlap,
            )

            for error in errors:
                st.warning(f"Could not process {error}")

            if not chunks:
                st.session_state.store = None
                st.session_state.indexed_signature = None
                st.session_state.indexed_files = []
                st.session_state.chunk_count = 0

                st.error(
                    "No text chunks could be created. Check that the PDFs "
                    "contain readable/selectable text."
                )
            else:
                try:
                    embeddings = OpenAIEmbeddings(
                        model="text-embedding-3-small",
                        api_key=api_key,
                    )

                    # All documents are embedded into ONE FAISS vector store.
                    st.session_state.store = FAISS.from_documents(
                        chunks,
                        embeddings,
                    )
                    st.session_state.indexed_signature = index_signature
                    st.session_state.indexed_files = processed_files
                    st.session_state.chunk_count = len(chunks)

                    st.success(
                        f"Successfully indexed {len(chunks)} chunks from "
                        f"{len(processed_files)} PDF document(s)."
                    )

                except Exception as exc:
                    st.session_state.store = None
                    st.session_state.indexed_signature = None
                    st.session_state.indexed_files = []
                    st.session_state.chunk_count = 0
                    st.error(f"FAISS index creation failed: {exc}")

    # Show index metrics and available documents.
    if st.session_state.store is not None:
        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric(
            "PDF documents",
            len(st.session_state.indexed_files),
        )
        metric_col2.metric(
            "Indexed chunks",
            st.session_state.chunk_count,
        )

        with st.expander("Documents in this index", expanded=False):
            for file_name in st.session_state.indexed_files:
                st.write(f"📄 {file_name}")

        st.divider()
        st.subheader("Ask your documents")

        question = st.text_input(
            "Enter your question",
            placeholder="Example: What is the leave policy for new joiners?",
        )

        ask_button = st.button(
            "Get answer",
            type="primary",
            disabled=not question.strip(),
        )

        if ask_button:
            try:
                with st.spinner(
                    "Searching the uploaded documents and preparing an answer..."
                ):
                    # Retrieve matching chunks from the shared multi-PDF index.
                    retrieved_docs = st.session_state.store.as_retriever(
                        search_kwargs={"k": int(top_k)}
                    ).invoke(question)

                    if not retrieved_docs:
                        st.warning(
                            "No relevant content was found in the uploaded PDFs."
                        )
                    else:
                        context_parts = []

                        for source_number, document in enumerate(
                            retrieved_docs,
                            start=1,
                        ):
                            file_name = document.metadata.get(
                                "file_name",
                                document.metadata.get("source", "Unknown file"),
                            )
                            page_number = document.metadata.get(
                                "page",
                                "Unknown",
                            )

                            context_parts.append(
                                f"[Source {source_number}: {file_name}, "
                                f"page {page_number}]\n"
                                f"{document.page_content}"
                            )

                        context = "\n\n---\n\n".join(context_parts)

                        # Prompt follows the sample project's RAG pattern:
                        # retrieve context -> prompt -> ChatOpenAI -> answer.
                        prompt = ChatPromptTemplate.from_messages(
                            [
                                (
                                    "system",
                                    """You are a document question-answering assistant.

Answer using ONLY the supplied document excerpts. Do not use outside knowledge.
If the excerpts do not contain enough information, say:
"I don't know from the provided documents."

Cite supporting evidence using the exact filename and page number supplied
in the context, for example [handbook.pdf, page 7].

IMPORTANT: Different uploaded documents may disagree. If the supplied
excerpts contain conflicting statements, do NOT silently choose one.
Explicitly say that the documents conflict, summarize each different
position, and cite the source file and page for each position.

Do not invent facts, filenames, page numbers, or citations.""",
                                ),
                                (
                                    "human",
                                    "Question:\n{question}\n\n"
                                    "Retrieved document excerpts:\n{context}\n\n"
                                    "Answer:",
                                ),
                            ]
                        )

                        llm = ChatOpenAI(
                            model=model_name,
                            temperature=0,
                            api_key=api_key,
                        )

                        rag_chain = prompt | llm
                        response = rag_chain.invoke(
                            {
                                "question": question,
                                "context": context,
                            }
                        )

                if retrieved_docs:
                    st.markdown("### Answer")
                    st.markdown(response.content)

                    # Display unique source file/page pairs from actual metadata.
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
                            st.caption(
                                f"📄 {file_name} — page {page_number}"
                            )

                    with st.expander("View retrieved text"):
                        for index, document in enumerate(
                            retrieved_docs,
                            start=1,
                        ):
                            file_name = document.metadata.get(
                                "file_name",
                                document.metadata.get("source", "Unknown file"),
                            )
                            page_number = document.metadata.get(
                                "page",
                                "Unknown",
                            )

                            st.markdown(
                                f"**Excerpt {index}: {file_name} — "
                                f"page {page_number}**"
                            )
                            st.write(document.page_content)
                            st.divider()

            except Exception as exc:
                st.error(f"Unable to answer the question: {exc}")

else:
    st.info("Upload one or more PDFs to build your shared document index.")


# Clear the current index independently of the upload branch.
if st.session_state.store is not None:
    if st.button("Clear indexed documents"):
        st.session_state.store = None
        st.session_state.indexed_signature = None
        st.session_state.indexed_files = []
        st.session_state.chunk_count = 0
        st.rerun()


st.caption(
    "The FAISS index is stored in Streamlit session state for this session. "
    "It is not persisted to disk after the session ends."
)
