from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
import pdfplumber
import glob

# --- Step 1: Extract text from all PDFs into a DataFrame ---
data = []

# You can either hardcode a list or scan a folder
pdf_files = glob.glob("./pdfs/*.pdf")  # put all your PDFs in a "pdfs" folder

for pdf_file in pdf_files:
    with pdfplumber.open(pdf_file) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:  # only add non-empty pages
                data.append({
                    "File": os.path.basename(pdf_file),
                    "Page": i + 1,
                    "Content": text
                })

df = pd.DataFrame(data)

# --- Step 2: Setup embeddings ---
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# --- Step 3: Setup vector database ---
db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

vector_store = Chroma(
    collection_name="utar_documents",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        document = Document(
            page_content=row["Content"],
            metadata={
                "file": row["File"],
                "page": row["Page"]
            },
            id=f"{row['File']}_{row['Page']}"
        )
        ids.append(f"{row['File']}_{row['Page']}")
        documents.append(document)

    vector_store.add_documents(documents=documents, ids=ids)

# --- Step 4: Setup retriever ---
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

print("✅ Retriever ready! You can now query content from multiple PDFs.")
