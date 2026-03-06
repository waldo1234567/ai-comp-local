import sqlite3
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path="D:/AI_Training/jarvis_vectors")
collection = client.get_or_create_collection(name="laptop_memory")

def add_to_vector_mem(name, metadata):
    embedding = model.encode(name).tolist()
    collection.add(
        documents=[name],
        embeddings=[embedding],
        metadatas=[metadata],
        ids=[name]
    )
    
def semantic_search(query):
    query_vec = model.encode(query).tolist()
    results = collection.query(query_embeddings=[query_vec], n_results=1)
    if results['metadatas'][0]: # type: ignore
        return results['metadatas'][0][0]  # type: ignore
    return None

def sync_sql_to_vector():
    conn = sqlite3.connect("D:/AI_Training/jarvis_memory.db")
    cursor = conn.cursor()
    cursor.execute("SELECT name, path FROM system_index")
    rows = cursor.fetchall()
    
    print(f">> Syncing {len(rows)} items to Vector Brain...")
    
    for name, path in rows:
        embedding = model.encode(name).tolist()
        
        collection.upsert(
            ids=[path],
            embeddings=[embedding],
            metadatas=[{"name": name, "path": path}],
            documents=[name]
        )
    
    conn.close()
    print(">> Sync complete. Jarvis now understands 'what' your files are.")
    
if __name__ == "__main__":
    sync_sql_to_vector()