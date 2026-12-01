from pathlib import Path

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# Step 1: Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Step 2: Connect to the embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Step 3: Connect to the existing ChromaDB
vector_store = Chroma(
    persist_directory=str(BASE_DIR / "chroma_db"),
    embedding_function=embeddings,
    collection_name="company_policies"
)

# Step 4: Connect to the LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Step 5: Create the prompt template
prompt = ChatPromptTemplate.from_template("""
You are a helpful customer support assistant for ShopEase.

Answer the customer's question using ONLY the context below.

If the answer is not available in the context,
say: "Sorry, I could not find this information in our company policies."

Do not invent information.

Context:
{context}

Customer Question:
{question}

Answer:
""")

# Step 6: Receive customer question
question = "How many days does standard delivery take?"

# Step 7: Retrieve relevant documents
results = vector_store.similarity_search(
    question,
    k=3
)

# Step 8: Combine retrieved document content
context = "\n\n".join(
    document.page_content for document in results
)

# Step 9: Prepare the prompt
final_prompt = prompt.invoke({
    "context": context,
    "question": question
})

# Step 10: Generate the answer
response = llm.invoke(final_prompt)

# Step 11: Display the answer
print("Customer Question:", question)
print("\nShopEase Customer Support Response:")
print(response.content)