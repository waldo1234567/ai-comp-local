import sqlite3

class LongTermMemory:
    def __init__(self, db_name="neuro_memory.db"):
        self.conn = sqlite3.connect(db_name)
        self.cursor = self.conn.cursor()
        self._setup_tables()

    def _setup_tables(self):
        # Stores facts like "likes_python: True"
        self.cursor.execute("""CREATE TABLE IF NOT EXISTS facts 
                            (key TEXT PRIMARY KEY, value TEXT, timestamp DATETIME)""")
        self.conn.commit()

    def store_fact(self, key, value):
        """Updates or inserts a learned fact."""
        self.cursor.execute("INSERT OR REPLACE INTO facts (key, value, timestamp) VALUES (?, ?, datetime('now'))", 
                            (key, value))
        self.conn.commit()

    def get_bio(self):
        """Fetches all facts to build the AI's internal 'Bio' of the user."""
        self.cursor.execute("SELECT key, value FROM facts")
        return {row[0]: row[1] for row in self.cursor.fetchall()}
    
    