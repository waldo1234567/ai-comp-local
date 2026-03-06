import sqlite3
import chromadb
from chromadb.config import Settings

SQLITE_PATH = "D:/AI_Training/jarvis_memory.db"
CHROMA_PATH = "D:/AI_Training/jarvis_vectors/"
COLLECTION_NAME = "system_index"

def reset_all():
    try:
        conn = sqlite3.connect(SQLITE_PATH)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM system_index")
        conn.commit()
        print(f">> SQLite: Cleared all entries from {SQLITE_PATH}.")
        conn.close()
    except Exception as e:
        print(f">> SQLite Error: {e}")
        
    
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f">> ChromaDB: Deleted collection '{COLLECTION_NAME}'.")
        except:
            print(">> ChromaDB: Collection not found or already deleted.")
            
        print(">> Creating fresh collection...")
        client.create_collection(name=COLLECTION_NAME)
        print(">> ChromaDB: New clean collection initialized.")
    except Exception as e:
        print(f">> ChromaDB Error: {e}")

    print("\n>> SYSTEM RESET COMPLETE. You can now run the new Folder-Only Scanner.")

if __name__ == "__main__":
    reset_all()