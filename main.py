from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Customer Support RAG API is running"}

@app.get("/ask")
def ask_question(question: str):
    return {
        "question": question,
        "answer": "Standard delivery generally takes 3-5 business days."
    }