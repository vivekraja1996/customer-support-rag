from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Step 2: Locate the company policy document
file_path = BASE_DIR / "data" / "company_policies.txt"

# Step 3: Read the policy document
with open(file_path, "r", encoding="utf-8") as file:
    policy_data = file.read()

# Step 4: Split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_text(policy_data)

# Step 5: Initialize the embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Step 6: Convert chunks into embeddings
vectors = embeddings.embed_documents(chunks)

# Step 7: Display the results
print("Embedding generation completed successfully!")
print("Total chunks:", len(chunks))
print("Total embeddings:", len(vectors))
print("Dimensions in each embedding:", len(vectors[0]))