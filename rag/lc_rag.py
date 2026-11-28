"""
This file is an upgrade from lc_test.py
The upgrades are :

-We dropped the loading. No more add_documents, as our chunks are already in the database. This will only read, no need of re-load.
-Added an interactive loop. Ask questions over and over, instead of one hardcoded search for test.
-Added the source filter. (filter={"source":....})
-Upgraded the search from similiary_search -> similarity_search_with_score, so we now get the distances back, not just chunks.
-Added the threshold. Drop far away chunks, and return "I don't know" when nothing is close.
-Added generation. Build the prompt and feed it to the LLM, that way we get an actual answer rather than just retrieved text
"""

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate #LCEL 

embeddings = OllamaEmbeddings(model="nomic-embed-text")
chat = ChatOllama(model="qwen3:4b-instruct")
vector_store = PGVector(
    embeddings=embeddings,
    collection_name="rag_warmup",
    connection="postgresql+psycopg://localhost/ragdb",
)

#Ask beach / gym
source = input("Which facility? (bondi_beach_rules / gym_rules): ")
while True:
    question = input("Ask: ")

    #Retrieve - with source filter and distances. Return docs most similar to query
    # This method is called similarity but for PGVector the score it returns is a distance.
    #Therefore the lower the output, the more similar it is.
    hits = vector_store.similarity_search_with_score(
        question, k=3, filter={"source":source}
    )
    for doc, score in hits:
        print(f"  [{score:.3f}] {doc.page_content[:40]}")

    #Threshold + per chunk filter
    good = [(doc, score) for doc, score in hits if score < 0.5]
    if not good:
        print ("\nI don't know, nothing relevant.\n")
        continue

    #Generate
    context = "\n\n".join(doc.page_content for doc, score in good)
    prompt = f""""Answer using ONLY the context below. If the answer isn't there, say "I don't know"

Context: {context}

Question: {question}"""
    print("\n" + chat.invoke(prompt).content + "\n") #ask_llm() in rag.py