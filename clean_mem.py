import os
import re
import sqlite3

def full_system_reset(db_path, vector_path):
    # 1. CLEAN SQL BIO (Hard Reset)
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Use DELETE FROM without a WHERE clause to clear all rows
        # while keeping the table schema intact
        cursor.execute("DELETE FROM long_term_facts")
        
        # Optional: Reset autoincrement IDs if you use them
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='long_term_facts'")
        
        conn.commit()
        conn.close()
        print("✅ SQL memory wiped clean.")
    except sqlite3.Error as e:
        print(f"❌ SQL Error: {e}")

    # 2. WIPE VECTOR DB
    import chromadb
    try:
        client = chromadb.PersistentClient(path=vector_path)
        client.delete_collection(name="long_term_memory")
        client.get_or_create_collection(name="long_term_memory")
        print("🧬 Vector DB: Semantic memory purged.")
    except Exception as e:
        print(f"⚠️ Vector Wipe Note: {e}")

    # 3. WIPE SHORT TERM MEMORY (The Deque/JSON file)
    # If you save your short-term history to a JSON file, delete it here.
    stm_file = "short_term_memory.json" # Adjust to your filename
    if os.path.exists(stm_file):
        os.remove(stm_file)
        print("🗑️ Short-Term Memory: Conversation history file deleted.")

full_system_reset("D:/AI_Training/test_neuro.db", "D:/AI_Training/neuro_vector_db")

    