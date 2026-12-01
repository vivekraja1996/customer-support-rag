from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Step 1: Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Step 2: Initialize the embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Step 3: Connect to the existing ChromaDB
vector_store = Chroma(
    persist_directory=str(BASE_DIR / "chroma_db"),
    embedding_function=embeddings,
    collection_name="company_policies"
)

# Step 4: Ask a customer question
question = "How many days does standard delivery take?"

# Step 5: Search for the 3 most relevant documents
results = vector_store.similarity_search(
    question,
    k=3
)

# Step 6: Display the retrieved documents
print("Customer Question:", question)
print("\nRelevant Policy Documents:")
print("--------------------------------")

for index, document in enumerate(results, start=1):
    print(f"\nResult {index}:")
    print(document.page_content)
    print("Source:", document.metadata)