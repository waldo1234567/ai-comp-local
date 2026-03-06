import os
import json
import networkx as nx
import pickle
from google import genai
from google.genai import types
from PyPDF2 import PdfReader
from dotenv import load_dotenv

load_dotenv()

KNOWLEDGE_ROOT = "D:/AI_Training/ext_knowledge"
GRAPH_SAVE_PATH = "D:/AI_Training/ext_knowledge/neuro_logic_map.gpickle"
API_KEY = os.getenv("api_key")


client = genai.Client(api_key=API_KEY)

G = nx.DiGraph()

def extract_logic_triplets(text):
    prompt = f"""
    Analyze the text below. Extract all key entities (People, Movies, Events, Slang) 
    and their relationships. 
    
    Format: A JSON list of objects like: {{"s": "PewDiePie", "r": "is_linked_to", "o": "Disney Scandal"}}
    
    TEXT: {text[:4000]} # Gemini's context window is large, but 4k is a good chunk.
    """
    
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            )
        )
        return json.loads(response.text) # type: ignore
        
    except Exception as e: 
        print(f"Error during API call: {e}")
        return []
    

def _normalize_field(val):
    """Safely convert a triplet field to a lowercase stripped string.

    Handles non-string values (bool, numbers, None) by converting to str.
    """
    if val is None:
        return ""
    if isinstance(val, str):
        return val.lower().strip()
    try:
        return str(val).lower().strip()
    except Exception:
        return ""
    

def process_pdf():
    categories = ["movies", "events", "slangs"]
    
    for cat in categories:
        folder_path = os.path.join(KNOWLEDGE_ROOT, cat)
        if not os.path.exists(folder_path): continue
        
        print(f"\n--- Processing Category: {cat.upper()} ---")
        
        for filename in os.listdir(folder_path):
            
            if filename.endswith(".pdf"):
                print(f"Reading {filename}...")
                
                filepath = os.path.join(folder_path, filename)
                
                reader = PdfReader(filepath)
                full_text = "".join([page.extract_text() for page in reader.pages])
                
                triplets = extract_logic_triplets(full_text)
                
                for t in triplets:
                    # Ensure triplet has required keys and normalize values
                    if not isinstance(t, dict):
                        print(f"Skipping non-dict triplet: {t}")
                        continue

                    sub = _normalize_field(t.get('s'))
                    obj = _normalize_field(t.get('o'))
                    rel = _normalize_field(t.get('r'))

                    if not sub or not rel:
                        print(f"Skipping incomplete triplet: {t}")
                        continue

                    G.add_edge(sub, obj, relation=rel, category=cat)
        
        with open(GRAPH_SAVE_PATH, "wb") as f:
            pickle.dump(G, f)
        print(f"\n[SUCCESS] Graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

if __name__ == "__main__":
    process_pdf()