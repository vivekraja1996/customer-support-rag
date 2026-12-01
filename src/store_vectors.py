from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Step 1: Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Step 2: Read the company policy document
file_path = BASE_DIR / "data" / "company_policies.txt"

with open(file_path, "r", encoding="utf-8") as file:
    policy_data = file.read()

# Step 3: Split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_text(policy_data)

# Step 4: Convert chunks into Documents
documents = [
    Document(
        page_content=chunk,
        metadata={"source": "company_policies.txt"}
    )
    for chunk in chunks
]

# Step 5: Initialize the embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Step 6: Create a ChromaDB database
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory=str(BASE_DIR / "chroma_db"),
    collection_name="company_policies"
)

# Step 7: Display the result
print("Documents stored in ChromaDB successfully!")
print("Total documents stored:", len(documents))
print("Database location:", BASE_DIR / "chroma_db")