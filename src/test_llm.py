from langchain_ollama import ChatOllama

# Step 1: Connect to the local Llama model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Step 2: Ask a question
response = llm.invoke(
    "Explain what RAG means in simple English."
)

# Step 3: Display the response
print("LLM Response:")
print(response.content)