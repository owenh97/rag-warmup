"""
This file, we integrate LangChain to shorten our code with pre-made functions.

add_documents() embeds and stores. The same thing as load.py insert loop
similarity_search embeds the question and retrieves the answer 

This file mainly tests to prove that the architecture works
"""

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_postgres import PGVector
from langchain_core.documents import Document
from pathlib import Path
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(model="nomic-embed-text")
chat = ChatOllama(model="qwen3:4b-instruct")

#Embedding function
vec = embeddings.embed_query("can I bring my dog")
print("vector length:", len(vec))

#Ask llm
print(chat.invoke("Say Hello in exactly 5 words").content)

vector_store = PGVector(
    embeddings=embeddings,
    collection_name="rag_warmup",
    connection="postgresql+psycopg://localhost/ragdb",
)

# add two documents (text+metadata). LangChain embeds + stores them itself
#This is basically the entire load.py. It embeds each doc and inserts it

docs = []
for file in Path("docs").glob("*.md"):
    source = file.stem
    for para in file.read_text(encoding="utf-8").split("\n\n"):
        if para.strip():
            docs.append(Document(page_content=para.strip(), metadata={"source": source}))

vector_store.add_documents(docs)
print(f"Added {len(docs)} documents")

# search , this is retrieve()
# The entire retrieve() function, which embeds the question, cosine search, return top-k, shorten into this func
hits = vector_store.similarity_search("can I bring my dog", k=2)
for h in hits:
    print(h.metadata["source"], "-", h.page_content)