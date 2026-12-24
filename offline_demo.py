import json
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    return "\n\n".join(
        f"[Page {i}]\n{page.extract_text() or ''}"
        for i, page in enumerate(reader.pages, start=1)
    )

def chunk_text(text, chunk_size=350, overlap=60):
    chunks, start = [], 0
    while start < len(text):
        c = text[start:start + chunk_size].strip()
        if c:
            chunks.append(c)
        start += chunk_size - overlap
    return chunks

if __name__ == "__main__":
    text = extract_text("sample_docs/ai_handbook.pdf")
    chunks = chunk_text(text)
    vec = TfidfVectorizer(stop_words="english")
    matrix = vec.fit_transform(chunks)

    print(f"Loaded sample_docs/ai_handbook.pdf -> {len(chunks)} chunks\n")
    queries = [
        "What are the five core stages of a standard RAG pipeline?",
        "Why is FAISS ideal for Streamlit prototypes?",
        "What metrics are used to evaluate a PDF Q&A application?"
    ]
    for q in queries:
        scores = cosine_similarity(vec.transform([q]), matrix).ravel()
        top_idx = scores.argsort()[::-1][0]
        print(f"Q: {q}")
        print(f"Top Match (score={scores[top_idx]:.4f}):\n{chunks[top_idx]}\n" + "-"*60)
