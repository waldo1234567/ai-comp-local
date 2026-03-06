import chromadb
from sentence_transformers import SentenceTransformer

# Setup same as your main script
CHROMA_PATH = "D:/AI_Training/chroma_db"
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
chroma = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma.get_collection(name="neuro_knowledge")

def debug_retrieval(query):
    # 1. Local Embedding
    query_vector = embed_model.encode(query).tolist()
    
    # 2. Query with distances (closeness score)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=5,
        include=["documents", "metadatas", "distances"]
    )
    
    print(f"\n--- RETRIEVAL BLOCK FOR: '{query}' ---")
    
    # 3. Inspect the "Thinking" process
    for i in range(len(results['documents'][0])):
        doc = results['documents'][0][i]
        meta = results['metadatas'][0][i]
        dist = results['distances'][0][i] # Lower is closer/better
        
        print(f"\n[RANK {i+1}] | SCORE: {round(dist, 4)}")
        print(f"TYPE: {meta['type'].upper()} | TITLE: {meta.get('title', 'N/A')}")
        print(f"CONTENT: {doc}")
        print("-" * 30)

if __name__ == "__main__":
    # Test with a broad question to see if it pulls 'TAKE' (Reports)
    debug_retrieval("Hey do you know Logan Paul?")