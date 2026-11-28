from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_postgres import PGVector

embeddings = OllamaEmbeddings(model="nomic-embed-text")
chat = ChatOllama(model="qwen3:4b-instruct")
vector_store = PGVector(
    embeddings=embeddings,
    collection_name="rag_warmup",
    connection="postgresql+psycopg://localhost/ragdb",
)

#Create the app
app = FastAPI()

class ChatRequest(BaseModel):
    question: str
    source : str

#Serve the web page
@app.get("/")
def home():
    return FileResponse("index.html")


#Chat endpoint
@app.post("/chat")
def chat_endpoint(req:ChatRequest):
    hits = vector_store.similarity_search_with_score(
        req.question, k=3, filter={"source":req.source}
    )

    #Threshold + per chunk filter
    good = [(doc, score) for doc, score in hits if score < 0.5]
    if not good:
        return {"answer": "I don't know. Nothing relevant."}

    #Generate
    context = "\n\n".join(doc.page_content for doc, score in good)
    prompt = f""""Answer using ONLY the context below. If the answer isn't there, say "I don't know"

Context: {context}

Question: {req.question}"""
    answer = chat.invoke(prompt).content
    return {"answer": answer}
