import os
import tempfile
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

st.set_page_config(page_title="PDF Q&A with RAG", page_icon="📄", layout="wide")
st.title("📄 Ask Your PDF (RAG Application)")
st.caption("Upload one or more PDF files, index them with FAISS, and ask questions using a local Llama LLM via Ollama.")

with st.sidebar:
    st.header("Configuration")
    model_name = st.text_input("Ollama Model", value="llama3.2")
    embed_model = st.text_input("Embedding Model", value="sentence-transformers/all-MiniLM-L6-v2")
    chunk_size = st.slider("Chunk Size", 300, 1500, 700, 50)
    chunk_overlap = st.slider("Chunk Overlap", 0, 300, 100, 20)
    top_k = st.slider("Top-K Chunks to Retrieve", 1, 8, 3)

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )
    process_btn = st.button("Process & Index PDFs", type="primary")


def extract_text(files):
    texts = []
    for f in files:
        reader = PdfReader(f)
        for i, page in enumerate(reader.pages, start=1):
            content = page.extract_text() or ""
            if content.strip():
                texts.append(f"[Source: {f.name} | Page {i}]\n{content}")
    return "\n\n".join(texts)


if process_btn and uploaded_files:
    with st.spinner("Extracting text, chunking, and building FAISS vector index..."):
        raw_text = extract_text(uploaded_files)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_text(raw_text)

        embeddings = HuggingFaceEmbeddings(model_name=embed_model)
        vectorstore = FAISS.from_texts(chunks, embedding=embeddings)

        os.makedirs("vector_index", exist_ok=True)
        vectorstore.save_local("vector_index")

        st.session_state["vectorstore"] = vectorstore
        st.session_state["num_chunks"] = len(chunks)
        st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} PDF(s)!")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your uploaded PDF(s)...")

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if "vectorstore" not in st.session_state:
            reply = "Please upload and process at least one PDF document in the sidebar first."
            st.warning(reply)
        else:
            docs = st.session_state["vectorstore"].similarity_search(question, k=top_k)
            context = "\n\n---\n\n".join([d.page_content for d in docs])
            prompt = (
                "You are a helpful assistant. Answer the question using ONLY the context below. "
                "If the answer is not in the context, say you do not know.\n\n"
                f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
            )
            try:
                llm = Ollama(model=model_name)
                reply = llm.invoke(prompt)
            except Exception as e:
                reply = (
                    f"**Note:** Could not connect to Ollama (`{model_name}`): `{e}`\n\n"
                    f"**Most Relevant Retrieved Excerpts:**\n\n{context}"
                )
            st.markdown(reply)
            with st.expander("View Retrieved Source Chunks"):
                for i, d in enumerate(docs, 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.text(d.page_content)

    st.session_state["messages"].append({"role": "assistant", "content": reply})
