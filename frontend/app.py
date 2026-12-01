
import os

import requests
import streamlit as st


API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
)


st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("Enterprise RAG Knowledge Assistant")
st.caption("Ask questions about your documents using local AI.")

st.divider()

st.subheader("Backend connection")

try:
    response = requests.get(
        f"{API_BASE_URL}/health",
        timeout=5,
    )
    response.raise_for_status()

    data = response.json()

    if data.get("status") == "ok":
        st.success("Connected to FastAPI")
    else:
        st.warning("Backend returned an unexpected status.")

except requests.RequestException:
    st.error(
        "Cannot connect to FastAPI. "
        "Make sure the backend server is running."
    )



st.divider()
st.subheader("Upload documents")

uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"],
    help="Maximum file size: 20 MB",
)

if uploaded_file is not None:
    st.write(f"Selected: {uploaded_file.name}")

    if st.button("Upload and index", type="primary"):
        with st.spinner("Processing document..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/documents/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        )
                    },
                    timeout=180,
                )

                if response.status_code == 201:
                    result = response.json()

                    st.success("Document indexed successfully!")

                    st.write(
                        f"**Filename:** {result['filename']}"
                    )
                    st.write(
                        f"**Pages indexed:** {result['pages_indexed']}"
                    )
                    st.write(
                        f"**Chunks created:** {result['chunks_created']}"
                    )
                    st.write(
                        f"**Total vectors:** {result['total_vectors']}"
                    )

                elif response.status_code == 409:
                    st.warning(
                        "This document has already been indexed."
                    )

                else:
                    st.error(
                        f"Upload failed: {response.text}"
                    )

            except requests.RequestException as exc:
                st.error(f"Cannot reach the API: {exc}")



st.divider()
st.subheader("Indexed documents")

if st.button("Refresh document list"):
    st.rerun()

try:
    response = requests.get(
        f"{API_BASE_URL}/documents",
        timeout=10,
    )
    response.raise_for_status()

    data = response.json()
    documents = data.get("documents", [])

    if not documents:
        st.info("No documents have been indexed yet.")
    else:
        st.write(f"**Total documents:** {len(documents)}")

        
    for document in documents:
        document_id = document["document_id"]

        with st.container(border=True):
            st.write(f"**{document['filename']}**")
            st.caption(f"Document ID: {document_id}")
            st.write(f"Chunks indexed: {document['chunk_count']}")

            confirm_delete = st.checkbox(
                "Confirm deletion",
                key=f"confirm_{document_id}",
            )

            if st.button(
                "Delete document",
                key=f"delete_{document_id}",
                disabled=not confirm_delete,
            ):
                try:
                    delete_response = requests.delete(
                        f"{API_BASE_URL}/documents/{document_id}",
                        timeout=30,
                    )
                    delete_response.raise_for_status()

                    st.success(
                        f"Deleted {document['filename']} successfully."
                    )
                    st.rerun()

                except requests.RequestException as exc:
                    st.error(f"Deletion failed: {exc}")


except requests.RequestException as exc:
    st.error(f"Could not load documents: {exc}")




st.divider()
st.subheader("Ask your documents")

question = st.text_input(
    "Enter your question",
    placeholder="What was the company's revenue in 2025?",
)

top_k = st.slider(
    "Number of retrieved passages",
    min_value=1,
    max_value=10,
    value=4,
)

if st.button("Generate answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving documents and generating answer..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/query",
                    json={
                        "question": question,
                        "k": top_k,
                    },
                    timeout=180,
                )

                response.raise_for_status()
                result = response.json()

                st.markdown("### Answer")
                st.write(result["answer"])

                st.markdown("### Retrieved sources")

                if not result["sources"]:
                    st.info("No supporting passages retrieved.")
                else:
                    for source in result["sources"]:
                        with st.expander(
                            f"[{source['id']}] "
                            f"{source['source']} — Page {source['page']}"):
                            st.write(
                                f"**Chunk ID:** {source['chunk_id']}"
                            )
                            st.write(
                                f"**FAISS distance:** {source['score']:.4f}"
                            )

                            st.markdown("**Retrieved passage:**")
                            st.write(source.get("text", "Passage not available."))

            except requests.RequestException as exc:
                st.error(f"Query failed: {exc}")

