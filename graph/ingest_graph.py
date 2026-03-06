import os
import chromadb
from sentence_transformers import SentenceTransformer
import json
import uuid
import pickle
import networkx as nx
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google import genai
from google.genai import types
import graspologic
from graspologic.partition import hierarchical_leiden
from PyPDF2 import PdfReader
from dotenv import load_dotenv

load_dotenv()

KNOWLEDGE_ROOT = "D:/AI_Training/ext_knowledge"
GRAPH_SAVE_PATH = "D:/AI_Training/ext_knowledge/neuro_logic_map.gpickle"
API_KEY = os.getenv("api_key")
CHROMA_PATH = "D:/AI_Training/chroma_db"
COLLECTION_NAME = "neuro_knowledge"

client = genai.Client(api_key=API_KEY)

class GraphRAGIndexer:
    def __init__(self, client_path=CHROMA_PATH, collection_name=COLLECTION_NAME, base_path=KNOWLEDGE_ROOT):
        self.base_path = base_path
        self.client = chromadb.PersistentClient(path=client_path)
        self.collection = self.client.get_or_create_collection(name=collection_name)

        self.graph = nx.MultiDiGraph()
        self.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            length_function=len,
            is_separator_regex=False,
        )
        
    def load_pdfs(self):
        subdirs = ['movies', 'events', 'slang']
        all_text = ""
        for subdir in subdirs:
            folder_path = os.path.join(self.base_path, subdir)
            if not os.path.exists(folder_path): continue
            
            for file in os.listdir(folder_path):
                if file.endswith(".pdf"):
                    reader = PdfReader(os.path.join(folder_path, file))
                    for page in reader.pages:
                        all_text += page.extract_text() + "\n"
        return all_text    
    
    def chunking(self, raw_text):
        return self.text_splitter.split_text(raw_text)
    
    def extraction(self, chunks): 
        response_schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "s": {"type": "string", "description": "The subject entity (source node)."},
                    "r": {"type": "string", "description": "The relationship or action between subject and object."},
                    "o": {"type": "string", "description": "The object entity (target node)."},
                    "d": {"type": "string", "description": "A concise summary of the context of this relationship."}
                },
                "required": ["s", "r", "o", "d"] 
            }
        }
        for chunk in tqdm(chunks, desc="Extracting knowledge"):
            prompt = f"Extract entities and relationships as a JSON list of triplets (s, r, o, d):\n{chunk}"
            try:
                response = client.models.generate_content(
                    model = "gemini-2.0-flash",
                    contents = prompt,
                    config = types.GenerateContentConfig(
                        response_mime_type = "application/json",
                        response_schema = response_schema
                    )
                )
                
                triplets = json.loads(response.text) # type: ignore
                
                for t in triplets:
                    self.graph.add_edge(
                        t['s'].lower(), 
                        t['o'].lower(), 
                        relation=t['r'], 
                        description= t.get('d', "No additional context.")
                    )
                    
                    local_vector = self.embed_model.encode(t['s']).tolist()
                    
                    self.collection.add(
                        ids=[str(uuid.uuid4())],
                        documents=[f"{t['s']} {t['r']} {t['o']}: {t['d']}"],
                        metadatas=[{"type": "fact", "title": t['s']}],
                        embeddings=[local_vector] # type: ignore
                    )
                    
            except Exception as e:
                print(f"Extraction error: {e}")
    
    def entity_resolution(self):
        """Merges duplicate nodes and summarizes multi-edge relationships."""
        for u, v in tqdm(list(self.graph.edges()), desc="Summarizing Edges"):
            edge_data = self.graph.get_edge_data(u, v)
            if len(edge_data) > 1:
                combined_desc = " ".join([d['description'] for d in edge_data.values()])
                prompt = f"Combine these related observations into one concise factual statement: {combined_desc}"
                summary = client.models.generate_content(model="gemini-2.0-flash", contents=prompt).text
                
                # Replace multiple edges with one summarized canonical edge
                self.graph.remove_edges_from([(u, v)])
                self.graph.add_edge(u, v, relation="summarized", description=summary)
                
    def detect_community(self):
        
        simple_undirected_g = nx.Graph()
        for u, v, data in self.graph.edges(data=True):
            if simple_undirected_g.has_edge(u, v):
                continue 
            simple_undirected_g.add_edge(u, v)
        print("Running community detection...")
        communities = hierarchical_leiden(simple_undirected_g, max_cluster_size=20)
        partition_dict = {
            c.node: c.cluster 
            for c in communities if c.is_final_cluster
        }
        
        for node, cluster_id in partition_dict.items():
            if node in self.graph:
                self.graph.nodes[node]['community_id'] = cluster_id
        return partition_dict

    def community_report(self):
        community_groups = {}
        for node, data in self.graph.nodes(data=True):
            c_id = data.get('community_id')
            community_groups.setdefault(c_id, []).append(node)
        
        for c_id, nodes in tqdm(community_groups.items(), desc="Generating Community Reports"):
            node_context = [self.graph.nodes[n].get('description', '') for n in nodes]
            edge_context = [d['description'] for u, v, d in self.graph.edges(nodes, data=True)]
            full_context = " ".join(node_context + edge_context)
            
            prompt = f"Write a comprehensive thematic report for this community of data: {full_context}"
            report = client.models.generate_content(model="gemini-2.0-flash", contents=prompt).text
            
            if report is None:
                continue
            
            report_vector = self.embed_model.encode(report).tolist()
            
            if not report_vector:
                continue

            self.collection.add(
                ids=[f"community_{c_id}"],
                documents=[report],
                metadatas=[{"type": "take", "title": f"Community {c_id} Report"}],
                embeddings=[report_vector] # type: ignore
            )
    def rebuild_graph_from_collection(self):
        print("Rebuilding graph from ChromaDB...")
        results = self.collection.get(where={"type": "fact"})
        
        for doc in tqdm(results['documents'], desc="Reconstructing Edges"):
            try:
                main_part, description = doc.split(": ", 1)
                parts = main_part.split(" ")
                s = parts[0].lower()
                o = parts[2].lower()
                r = parts[1]
                
                self.graph.add_edge(s, o, relation=r, description=description)
            except Exception as e:
                continue
                
        print(f"Graph rebuilt with {len(self.graph.edges)} edges.")
    
    def save(self, save_path = GRAPH_SAVE_PATH):
        with open(save_path, "wb") as f:
            pickle.dump(self.graph, f)
            
if __name__ == "__main__":
    pipeline = GraphRAGIndexer(base_path=KNOWLEDGE_ROOT)
    if os.path.exists(GRAPH_SAVE_PATH):
        with open(GRAPH_SAVE_PATH, "rb") as f:
            pipeline.graph = pickle.load(f)
    else:
        # Emergency rebuild from the ChromaDB you just filled
        pipeline.rebuild_graph_from_collection()
    pipeline.detect_community()
    pipeline.community_report()
    pipeline.save()