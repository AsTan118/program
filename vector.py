from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
import pdfplumber

# --- Step 1: Extract text from PDF into a DataFrame ---
data = []
with pdfplumber.open("1.0_INTRODUCTION.pdf") as pdf:
    for i, page in enumerate(pdf.pages):
        text = page.extract_text()
        if text:  # only add non-empty pages
            data.append({
                "Page": i + 1,
                "Content": text
            })

df = pd.DataFrame(data)

# --- Step 2: Setup embeddings ---
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# --- Step 3: Setup vector database ---
db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        document = Document(
            page_content=row["Content"],   # use the extracted PDF text
            metadata={"page": row["Page"]},
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)

vector_store = Chroma(
    collection_name="utar_documents",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

# --- Step 4: Setup retriever ---
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)

print("✅ Retriever ready! You can now query your PDF content.")
# --- Step 5: Save the vector store ---