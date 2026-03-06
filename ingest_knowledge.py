import os
import chromadb
from chromadb.utils import embedding_functions
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm
import fitz

DB_PATH = "D:/AI_Training/chroma_db"
KNOWLEDGE_DIR = "D:/AI_Training/ext_knowledge"
COLLECTION_NAME = "neuro_knowledge"

CATEGORIES = {
    "movies": "movie",
    "events": "event", 
    "slangs": "slang",
}

client = chromadb.PersistentClient(path=DB_PATH)

embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embed_fn, # type: ignore
    metadata={"hnsw:space": "cosine"}
)

def extract_opinionated_sentences(text):
    """Pull sentences with judgment words"""
    import re
    
    indicators = [
        r'controversial', r'critic', r'debat', r'shame', r'disgrace',
        r'outrage', r'defend', r'justif', r'backlash', r'scandal',
        r'offensive', r'insensitive', r'provoked', r'sparked',
        r'accused', r'denounced', r'condemned', r'praised', r'celebrated',
        r'dismissed', r'mocked', r'ridiculed', r'applauded', r'vilified',
        r'notorious', r'infamous', r'polarizing', r'divisive'
    ]
    
    sentences = re.split(r'(?<=[.!?])\s+', text[:50000])  # Limit text size
    
    opinions = []
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 50 or len(sent) > 300:  # Skip too short/long
            continue
        
        if any(re.search(pattern, sent, re.IGNORECASE) for pattern in indicators):
            # Clean up
            sent = re.sub(r'\s+', ' ', sent)
            opinions.append(sent)
    
    # Return as single text for splitting
    return " ".join(opinions[:15])

def process_and_ingest():
    fact_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    
    take_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,  # Short opinion chunks
        chunk_overlap=50,
        separators=[". ", "! ", "? ", "\n"]  # Sentence-first
    )

    total_chunks_added = 0
    
    for folder_name, category_tag in CATEGORIES.items():
        folder_path = os.path.join(KNOWLEDGE_DIR, folder_name)
        
        if not os.path.exists(folder_path):
            print(f"[SKIP] Folder not found: {folder_path}")
            continue
        
        print(f"\n--- Processing Category: {category_tag.upper()} ---")
        
        files = [f for f in os.listdir(folder_path) if f.endswith(".pdf")]
        
        for file in tqdm(files, desc=f"Processing {category_tag} PDFs"):
            file_path = os.path.join(folder_path, file)
            
            clean_name = file.replace(".pdf", "").replace(" ", "_").lower()
            doc_id_prefix = f"{category_tag}_{clean_name}"

            # Check if already exists to avoid duplicates
            existing = collection.get(ids=[f"{doc_id_prefix}_fact_0"])
            if existing['ids']:
                continue
            
            try:
                # Attempt to read PDF metadata (title) using PyMuPDF
                try:
                    pdf_doc = fitz.open(file_path)
                    pdf_meta = pdf_doc.metadata or {}
                    pdf_title = pdf_meta.get('title') or ""
                    pdf_doc.close()
                except Exception:
                    pdf_title = ""

                loader = PyMuPDFLoader(file_path)
                raw_docs = loader.load()
                full_text = "\n\n".join([d.page_content for d in raw_docs])
                # B. Chunk Text
                fact_chunks = fact_splitter.split_text(full_text)
                
                fact_ids = []
                fact_docs = []
                fact_metas = []
                
                for i, chunk in enumerate(fact_chunks[:5]):  # Limit facts
                    fact_ids.append(f"{doc_id_prefix}_fact_{i}")
                    fact_docs.append(chunk)
                    fact_metas.append({
                        "source": file,
                        "category": category_tag,
                        "topic": clean_name,
                        "type": "fact",  # Mark as fact
                        "page": i,
                        "title": pdf_title
                    })
                
                opinion_text = extract_opinionated_sentences(full_text)
                take_chunks = take_splitter.split_text(opinion_text) if opinion_text else []
                
                take_ids = []
                take_docs = []
                take_metas = []
                
                for i, chunk in enumerate(take_chunks[:10]):  # More takes allowed
                    take_ids.append(f"{doc_id_prefix}_take_{i}")
                    take_docs.append(chunk)
                    take_metas.append({
                        "source": file,
                        "category": category_tag,
                        "topic": clean_name,
                        "type": "take",  
                        "page": i,
                        "title": pdf_title
                    })
                
                all_ids = fact_ids + take_ids
                all_docs = fact_docs + take_docs
                all_metas = fact_metas + take_metas
                
                if all_ids:
                    collection.add(ids=all_ids, documents=all_docs, metadatas=all_metas)
                    total_chunks_added += len(all_ids)
                    print(f"  {file}: {len(fact_ids)} facts, {len(take_ids)} takes")
                
            except Exception as e:
                print(f"[ERROR] Processing {file_path}: {e}")
                
    print(f"\n[DONE] Successfully added {total_chunks_added} new memory chunks.")
    print(f"Database saved at: {DB_PATH}")
    
if __name__ == "__main__":
    process_and_ingest()