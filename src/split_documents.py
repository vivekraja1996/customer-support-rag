from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Get the root directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent

# Step 2: Define the path of the company policy file
file_path = BASE_DIR / "data" / "company_policies.txt"

# Step 3: Open and read the policy document
with open(file_path, "r", encoding="utf-8") as file:
    policy_data = file.read()

# Step 4: Initialize the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Step 5: Divide the policy document into smaller chunks
chunks = text_splitter.split_text(policy_data)

# Step 6: Display the total number of chunks
print("Document splitting completed successfully!")
print("Total number of chunks generated:", len(chunks))

# Step 7: Display each generated chunk
for index, chunk in enumerate(chunks, start=1):
    print(f"\n========== CHUNK {index} ==========")
    print(chunk)