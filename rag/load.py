"""
This load.py file only index and embed the chunks into PostgreSQL, 
we exclude the CHAT_MODEL because we want to store the chunks locally once and for all.

"""

# Postgres + pgvector

# Embedding -> still python, nomic, and embed()
# Storing the vectors -> was in numpy; now a Postgres table
# Searching the vectors -> was numpy cosine; now a SQL query the database runs

#SQL Commands

"""
psql ragdb -c "CREATE EXTENSION IF NOT EXISTS vector;"  
This enables the vector feature 

psql ragdb -c "CREATE TABLE chunks (id serial PRIMARY KEY, content text, embedding vector(768));"
Create a table named chunks with these columns. Serial = index. Content = chunk text, the text is sitting here ready for the LLM.
Embedding vector(768) = the 768 numbers from nomic, 768 nums just representing that paragraph alone

"""

import requests
import numpy as np
import psycopg #Line between Python and Postgres
from pathlib import Path 
from pgvector.psycopg import register_vector #Helper so psycopg knows how to hand the numpy vectors to the vector column without manually formatting them

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"

def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    return np.array(r.json()["embeddings"])

# Chunk (same as rag.py)
chunks = []
for file in Path("docs").glob("*.md"):
    source = file.stem  #file.stem is the filename without .md
    for p in file.read_text(encoding="utf-8").split("\n\n"):
        if p.strip():
            chunks.append((source,p.strip())) #Place a name tag (source) for each chunk, so we bundle them as on pair, so that we can retrieve on diff MD

print (chunks[0])
# EMBED once
texts = [text for source, text in chunks]
vectors = embed(texts)

#Store in Postgres
conn = psycopg.connect("dbname=ragdb") #connects Python script to ragdb database
register_vector(conn)                  #teach psycopg the vector type, so that we can pass a Python list into INSERT or SELECT query
cur = conn.cursor()                    #cursor = the objective we use to send SQL commands to PostgreSQL and read the results back into Python

cur.execute("DELETE FROM chunks")      #clear old rows, so that no duplications

for (source, content), vec in zip(chunks, vectors):
    cur.execute(
        "INSERT INTO chunks (source, content, embedding) VALUES (%s, %s, %s)",
        (source, content, vec)                 #text + its vector, into one row
    )

conn.commit()                           #save it
conn.close()
print(f"Loaded {len(chunks)} chunks into Postgres")

