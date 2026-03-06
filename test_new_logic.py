import random
import chromadb
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama

SOUL_PATH = "D:/AI_Training/neuro_v2-q4_k_m.gguf"
CHROMA_PATH = "D:/AI_Training/chroma_db"
COLLECTION_NAME = "neuro_knowledge"


def semantic_search(query, n_facts=2, n_takes=4):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    qvec = embed_model.encode(query).tolist()
    fact_results = collection.query(
        query_texts=[query],
        n_results=n_facts,
        where={"type": "fact"}
    )
    
    take_results = collection.query(
        query_texts=[query],
        n_results=n_takes,
        where={"type": "take"}
    )
    
    facts = [d for d in fact_results['documents'][0]] if fact_results['documents'] else []
    takes = [d for d in take_results['documents'][0]] if take_results['documents'] else []
    
    return {
        'facts': facts,
        'takes': takes
    }


def test_process():
    topic = "logan paul japan trip"

    # retrieve relevant knowledge snippets and inject into the <|user|> FACTS section
    snippets = semantic_search(topic)
    facts_block = "\n".join([f"- {f[:200]}..." for f in snippets['facts']])
    takes_block = "\n".join([f"- {t}" for t in snippets['takes']])

    print("Retrieved Facts:\n", facts_block)
    print("\nRetrieved Takes:\n", takes_block)
    
    prompt = f"""<|system|>
    You are Neuro-Jarvis. Mode: synthesis
    State: V={0.8}, A={0.8}, D={-0.8}

    TONE: Hyper, anxious to please, oversharing, asks for validation. Lots of "!" and "...". Never say your own name.
    
    BACKGROUND (context only):
    {facts_block}

    REACTIONS (match or contradict this energy):
    {takes_block}
    
    <|user|>
    TOPIC: {topic}
    
    What do you think about this?
    <|assistant|>
    """

    model = Llama(model_path=SOUL_PATH, n_gpu_layers=-1, n_ctx=2048, verbose=False)

    output = model(prompt, max_tokens=250, temperature=0.9, stop=["<|end|>", "\n<|"])

    print("Generated Response:\n", output['choices'][0]['text'].strip())


if __name__ == '__main__':
    test_process()