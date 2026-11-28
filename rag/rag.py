import requests
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text" #This takes text and returns a list of 768 numbers (a vector)
CHAT_MODEL = "qwen3:4b-instruct" #Takes the prompt and writes text back

#Sending requests to our embed model
def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input":texts}) #Send requests to Ollama, the endpoint
    return np.array(r.json()["embeddings"]) #Convert into np array

#send requests to our LLM
def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model":CHAT_MODEL, "stream":False,        #stream=False meaning we are going to get our entire msg at once
        "messages":[{"role": "user", "content": prompt}]
    })
    return r.json()["message"]["content"]


"""
#Comment out this section as chunking is now load.py's job
#Chunking
chunks=[]
for file in Path("docs").glob("*.md"): #Go to folder "docs", look for any docs end in .md
    chunks += [p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()]
#Initially .split("n\n"), this causes split into 1 chunk only

#Vector Embedding

chunk_vectors = embed(chunks)  
print(f"Indexed {len(chunks)} chunks\n")

#Visualise the split chunks
for i, c in enumerate(chunks):
    print(f"--- chunk {i} ---\n{c[:60]}...\n")
"""

# Open the database once
conn = psycopg.connect("dbname=ragdb")
register_vector(conn)

#Searching (Cosine Similarity)
#We turn the question user asks, then score it against every chunk with cosine similarity
#Closer to 1 means closer in meaning, So The Higher the better

#Pgvector <=> : distance. The lower the better

def retrieve(question, k=3): #k defines how many chunks we want to return for any question
    q = embed([question])[0] #Turn question into vector 
    rows = conn.execute(
        "SELECT content, embedding <=> %s AS distance FROM chunks "
        "WHERE source = %s "
        "ORDER BY distance LIMIT %s",
        (q, source, k)
    ).fetchall()
    return rows            #list of (content, distance)

#call the LLM

source = input("Which facility? (bondi_beach_rules / gym_rules): ")
while True:
    question = input("Ask: ")
    results = retrieve(question, k=3)

    # See what came back and how close each is
    for content, distance in results:
        print (f"  [{distance:.3f}] {content[:40]}")

    #keep only chunks that are close
    good = [(c, d) for c, d in results if d < 0.5]

    if not good:
        print ("\nI don't know. Nothing relevant in the documents.\n")
        continue
    
    context = "\n\n".join(c for c, d in good)
    prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know". 

Context:
{context}

Question: {question}"""
    print("\n" + ask_llm(prompt) + "\n")

"""
So far : 4 steps 

1. Chunking : we took the Bondi doc and cut it into 8 small pieces, one per topic.
Why : so we can later grab just the dog rule without dragging in the barbecue rule. 
Small pieces = precise answer

2. Embedding (Vector embedding): we fed each chunk to the nomic model, which turned each one into a list of 768 numbers (a location in meaning)
Why : Computers cant compare meaning, but they can compare numbers
Turning text into numbers lets you measure which pieces are similar

3. Retrieving (scoring) : when we ask a question, we turn the question into numbers too, 
then compare it against all 8 chunks and keep the closest 3.
Why : The model can't read our whole library every time. We pick the 3 most relevant pieces to show it

4. Generating : we paste those 3 chunks plus our question into qwen3, and tell it to 
answer only using this
Why : qwen3 is great with words, but doesnt know our doc. We hand it facts, and it will answer.
"""
