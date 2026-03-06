import asyncio
import chromadb
from sentence_transformers import SentenceTransformer
import uuid
import re
import sqlite3
import json
from collections import deque
from datetime import datetime

class MemoryEngine:
    def __init__(self, db_path="D:/AI_Training/test_neuro.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self._setup_db()
        
        # SHORT-TERM: Last 10 exchanges kept in RAM for speed
        self.short_term = deque(maxlen=10)
        
        self.knowledge_queue = deque(maxlen=1)
        
        self.vector_client = chromadb.PersistentClient(path="D:/AI_Training/neuro_vector_db")
        self.collection = self.vector_client.get_or_create_collection(name="long_term_memory")
        
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')

    def _setup_db(self):
        # Table 1: Persistent Facts (Bio, Preferences, Paths)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS long_term_facts (
                key TEXT PRIMARY KEY, 
                value TEXT, 
                last_updated DATETIME
            )""")
        
        # Table 2: Episodic Memory (Daily Summaries)
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                summary TEXT
            )""")
        self.conn.commit()

    # --- LONG TERM LOGIC ---
    def commit_fact(self, key, value):
        """Saves a permanent fact (e.g., 'favorite_language', 'Python')"""
        self.cursor.execute("""
            INSERT OR REPLACE INTO long_term_facts (key, value, last_updated) 
            VALUES (?, ?, ?)""", (key, str(value), datetime.now()))
        self.conn.commit()

    def get_bio(self):
        """Builds a bio dictionary from the DB for the prompt."""
        self.cursor.execute("SELECT key, value FROM long_term_facts")
        return {row[0]: row[1] for row in self.cursor.fetchall()}

    
    def retain_knowledge(self, facts, takes, topic,context_str):
        entry = {
            "topic": topic,
            "facts": facts[:2],
            "takes": takes[:2],
            "retained_at": datetime.now().isoformat(),
            "context_str": context_str
        }

        for i , existing in enumerate(self.knowledge_queue):
            if existing['topic'] == topic:
                existing['facts'] = self._merge_unique(existing['facts'], entry['facts'])
                existing['takes'] = self._merge_unique(existing['takes'], entry['takes'])
                
                existing['retained_at'] = entry['retained_at']
                existing['context_str'] = entry['context_str']
                                
                self.knowledge_queue.remove(existing)
                self.knowledge_queue.append(existing)
                
                print(f"[Knowledge updated: {topic}]")
                return
        
        self.knowledge_queue.append(entry)
        print(f"[Knowledge retained: {topic} (queue: {len(self.knowledge_queue)}/3)]")
        
    
    def _merge_unique(self, existing, new):
        seen = set(e[:50].lower() for e in existing)
        merged = list(existing)
        for item in new:
            key = item[:50].lower()
            if key not in seen:
                seen.add(key)
                merged.append(item)
        return merged[-3:]
    
    def get_knowledge_context(self):
        if not self.knowledge_queue:
            return ""
        
        sections = []
        for entry in self.knowledge_queue:
            topic = entry['topic']
            facts = entry.get('facts', [])
            takes = entry.get('takes', [])
            context = entry.get('context_str', '')
            
            if not facts and not takes:
                continue
            
            context_str = context if context else ""
            fact_str = "\n".join(f"- {f}" for f in facts) if facts else "No key facts."
            takes_str = "\n".join(f"- {t}" for t in takes) if takes else "No key takes."
            
            
            sections.append(f"Topic: {topic}\n Summary: {context_str} \nFacts:\n{fact_str}\nTakes:\n{takes_str}")
        
        return "\n\n".join(sections)

    def clear_knowledge_queue(self, topic):
        if topic:
            self.knowledge_queue = deque(
                [e for e in self.knowledge_queue if e['topic'] != topic],
                maxlen=1
            )
            print(f"[Knowledge cleared: {topic}]")
        else:
            self.knowledge_queue.clear()
            print("[Knowledge queue cleared]")
    
    # --- SHORT TERM LOGIC ---
    def add_chat(self, role, content):
        self.short_term.append({"role": role, "content": content})

    def get_recent_chat_string(self, limit=5):
        history = list(self.short_term)
        recent = history[-limit:] if history else []
        
        lines = []
        for m in recent:
            role = m['role']
            content = m['content']
            
            if role == 'system':
                continue
            elif role == 'user':
                lines.append(f"<|user|>\n{content}")
            elif role == 'assistant':
                lines.append(f"<|assistant|>\n{content}")
        
        return "\n".join(lines) 

    
    def print_short_term(self):
        print(f"SHORT TERM MEM: {self.short_term}")
    
    # --- THE "DEEP" PART: Summarization ---
    def archive_session(self, summary_text):
        """Saves a summary of the current session to episodic memory."""
        self.cursor.execute("INSERT INTO episodes (date, summary) VALUES (?, ?)", 
                            (datetime.now().strftime("%Y-%m-%d"), summary_text))
        self.conn.commit()

    def get_last_summary(self):
        self.cursor.execute("SELECT summary FROM episodes ORDER BY id DESC LIMIT 1")
        row = self.cursor.fetchone()
        return row[0] if row else "No previous sessions recorded."

    def get_full_context_for_brain(self):
        """Connects everything for the Reasoning Brain's prompt."""
        bio = self.get_bio()
        history = list(self.short_term)
        last_summary = self.get_last_summary()
        
        return {
            "bio": bio,
            "recent_history": history,
            "last_session_context": last_summary
        }
        
    def save_current_mood(self, vad_vector):
        """Saves the VAD state so it survives a restart."""
        self.commit_fact("last_vad_state", json.dumps(vad_vector))

    def load_last_mood(self):
        """Recalls how she felt when you last spoke."""
        bio = self.get_bio()
        if "last_vad_state" in bio:
            return json.loads(bio["last_vad_state"])
        return [0.5, 0.5, 0.5]
        
    def run_librarian(self, model="phi3:3.8b", current_vad=None):
        history = list(self.short_term)
        
        if not history: return
        
        transcript = "\n".join([f"{m['role']}: {m['content']}" for m in history])
        
        prompt = f"""
        Analyze this transcript and the current mood {current_vad}.
        
        Transcript:
        {transcript}

        1. Extract new facts about the user (name, hobbies, etc.).
        2. Determine the current 'Relationship Vibe' (e.g., 'User is being annoying', 'You are feeling playful').
        3. Suggest a 'Proactive Topic' based on what's missing in the Bio.

        Return ONLY JSON: 
        {{"facts": {{"key": "value"}}, "vibe": "...", "proactive_topic": "..."}}
        """

        from ollama import chat
        
        try:
            response = chat(model=model, messages=[{'role': 'user', 'content': prompt}])
            raw_content = response['message']['content']
            
            json_match = re.search(r'\{.*\}', raw_content, re.DOTALL)
            if json_match:
                clean_json = json_match.group().replace("'", '"') 
                data = json.loads(clean_json)
                
                user_facts = data.get("facts", {})
                for k, v in user_facts.items():
                    clean_k = k.lower().replace(" ", "_").strip()
                    self.commit_fact(clean_k, str(v).strip())
                    print(f"LIBRARIAN: Fact -> {clean_k}: {v}")
                
                # Now safely extract
                vibe = data.get("vibe", "Neutral")
                hook = data.get("proactive_topic", "None")
                
                self.commit_fact("relationship_status", vibe)
                self.commit_fact("next_hook", hook)
                
                archive_text = f"Context: {vibe}. Interaction: {raw_content}"
                self.add_vector_memory(archive_text, current_vad, vibe)
                
                print(f" LIBRARIAN: Vibe updated to '{vibe}'")
        except Exception as e:
            print(f" Librarian failed to parse: {e}")
            
    def add_vector_memory(self, summary, vad_state, vibe):
        embedding = self.encoder.encode(summary).tolist()
        
        self.collection.add(
            ids=[str(uuid.uuid4())],
            embeddings=[embedding],
            documents=[summary],
            metadatas=[{
                "vad": str(vad_state), 
                "vibe": vibe,
                "timestamp": str(asyncio.get_event_loop().time())
            }]
        )
        
        print(f"VECTOR DB: Embedded new summary.")
        
    def query_past_vibes(self, current_input):
        query_embedding = self.encoder.encode(current_input).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=2
        )
        return results['documents'][0] if results['documents'] else []
            
    
    