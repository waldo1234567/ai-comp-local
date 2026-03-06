


from collections import defaultdict
import os
import re
import chromadb
from sentence_transformers import SentenceTransformer
import networkx as nx
import pickle
from memory_management.context_optimizer import ContextOptimizer  

class KnowledgeBase:
    def __init__(self, client_path, collection):
        self.client = chromadb.PersistentClient(path=client_path)
        self.collection = self.client.get_collection(name=collection)
    
    def _group_by_topic(self, items, scores, titles, metadatas=None):
        groups = defaultdict(lambda: {"items": [], "scores": [], "metadatas": []})
        for i, (item, score, title) in enumerate(zip(items, scores, titles)):
            key = title if title else "general"
            groups[key]["items"].append(item)
            groups[key]["scores"].append(score)
            if metadatas and i < len(metadatas):
                groups[key]["metadatas"].append(metadatas[i])
            else:
                groups[key]["metadatas"].append({})
        return groups
    
    def _associate_takes_with_entities(self, take_groups, entity_names):
        entity_takes = defaultdict(list)
        for take_title, data in take_groups.items():
            if "community" in take_title.lower():
                for i, metadata in enumerate(data.get("metadatas", [])):
                    if i < len(data["items"]):
                        take_text = data["items"][i].lower()
                        for entity in entity_names:
                            if entity.lower() in take_text:
                                entity_takes[entity].append(data["items"][i])
            else:
                for entity in entity_names:
                    if take_title.lower() == entity.lower():
                        entity_takes[entity].extend(data["items"])
        return entity_takes
    
    def _filter_by_topic(self, groups, base_threshold=0.65, max_per_topic=2):
        filtered = {}
        for topic, data in groups.items():
            if not data["scores"]:
                continue
            best_score = min(data["scores"])
            effective_threshold = base_threshold
            if best_score > base_threshold and best_score < (base_threshold + 0.30):
                effective_threshold = best_score + 0.10
            
            kept_items = []
            for item, score in zip(data["items"], data["scores"]):
                if score <= effective_threshold:
                    kept_items.append(item)
                    if len(kept_items) >= max_per_topic:
                        break
            
            if not kept_items and best_score <= 0.95:
                best_idx = data["scores"].index(best_score)
                kept_items = [data["items"][best_idx]]
                
            if kept_items:
                filtered[topic] = kept_items
        return filtered

    def search(self, query, n_facts=6, n_takes=2):
        try:
            fact_results = self.collection.query(
                query_texts=[query], n_results=n_facts, where={"type": "fact"}
            )
            take_results = self.collection.query(
                query_texts=[query], n_results=n_takes, where={"type": "take"}
            )
        except Exception as e:
            print(f"Query error: {e}")
            return {"facts": [], "takes": [], "fact_scores": [], "take_scores": [], 
                    "fact_titles": [], "take_titles": [], "all_titles": [],
                    "fact_metadatas": [], "take_metadatas": []}

        facts = fact_results.get('documents', [[]])[0] if fact_results.get('documents') else []
        takes = take_results.get('documents', [[]])[0] if take_results.get('documents') else []
        fact_scores = fact_results.get('distances', [[]])[0] if fact_results.get('distances') else []
        take_scores = take_results.get('distances', [[]])[0] if take_results.get('distances') else []
        
        if len(fact_scores) < len(facts):
            fact_scores = list(fact_scores) + [1.0] * (len(facts) - len(fact_scores))
        if len(take_scores) < len(takes):
            take_scores = list(take_scores) + [1.0] * (len(takes) - len(take_scores))

        fact_metas = fact_results.get('metadatas', [[]])[0] if fact_results.get('metadatas') else []
        take_metas = take_results.get('metadatas', [[]])[0] if take_results.get('metadatas') else []
        
        fact_titles, fact_metadatas = [], []
        for m in fact_metas:
            fact_titles.append(m.get('title', 'Unknown') if isinstance(m, dict) else 'Unknown')
            fact_metadatas.append(m if isinstance(m, dict) else {})
        take_titles, take_metadatas = [], []
        for m in take_metas:
            take_titles.append(m.get('title', 'Unknown') if isinstance(m, dict) else 'Unknown')
            take_metadatas.append(m if isinstance(m, dict) else {})
        
        while len(fact_titles) < len(facts):
            fact_titles.append('Unknown')
            fact_metadatas.append({})
        while len(take_titles) < len(takes):
            take_titles.append('Unknown')
            take_metadatas.append({})
        
        all_titles = list(set([t for t in fact_titles + take_titles if t and t != 'Unknown']))
        
        return {
            'facts': facts, 'takes': takes,
            'fact_scores': fact_scores, 'take_scores': take_scores,
            'fact_titles': fact_titles, 'take_titles': take_titles,
            'all_titles': all_titles,
            'fact_metadatas': fact_metadatas, 'take_metadatas': take_metadatas
        }
    
    def graph_walk(self, entities, max_edges=2):
        graph_path = "D:/AI_Training/ext_knowledge/neuro_logic_map.gpickle"
        if not os.path.exists(graph_path):
            return []
        try:
            with open(graph_path, 'rb') as f:
                G = pickle.load(f)
        except:
            return []
        
        discovered = []
        for entity in entities:
            e_node = str(entity).lower().strip()
            if G.has_node(e_node):
                for neighbor in G.neighbors(e_node):
                    edge_data = G.get_edge_data(e_node, neighbor)
                    if isinstance(edge_data, dict):
                        for data in edge_data.values():
                            discovered.append({
                                'source': entity,
                                'relation': data.get('relation', 'related to'),
                                'target': neighbor
                            })
        
        # Prioritize interesting relations
        priority = ['controversy', 'antisemitism', 'featured', 'terminated', 'cancelled', 'accused']
        def score(r):
            return sum(1 for p in priority if p in r['relation'].lower())
        discovered.sort(key=score, reverse=True)
        return discovered[:max_edges]
    
    def hybrid_search(self, query, base_threshold=0.70, max_total_chars=500):
        """
        Ultra-compact search for small models (1.5B params).
        Hard limit: 500 characters max.
        """
        results = self.search(query, n_facts=4, n_takes=2)
    
        if not results['facts'] and not results['takes']:
            return {"context_str": "", "facts": [], "takes": [], "topics": []}
        
        # Group
        fact_groups = self._group_by_topic(results['facts'], results['fact_scores'], 
                                        results['fact_titles'], results['fact_metadatas'])
        take_groups = self._group_by_topic(results['takes'], results['take_scores'], 
                                        results['take_titles'], results['take_metadatas'])
        
        filtered_facts = self._filter_by_topic(fact_groups, base_threshold, max_per_topic=2)
        entity_names = list(filtered_facts.keys())
        associated_takes = self._associate_takes_with_entities(take_groups, entity_names)
        
        parts = []
        all_facts = []
        all_takes = []
        
        for topic in entity_names[:1]:  # ONLY FIRST TOPIC
            # Get take - just first sentence, max 80 chars
            take_summary = ""
            if topic in associated_takes and associated_takes[topic]:
                take_text = associated_takes[topic][0]
                all_takes.append(take_text)
                first_sentence = take_text.split('.')[0] if '.' in take_text else take_text[:80]
                first_sentence = re.sub(r'#{1,6}\s*', '', first_sentence)  # Remove ###
                first_sentence = re.sub(r'\*\*', '', first_sentence)  # Remove **
                take_summary = first_sentence[:80]
            
            # Get facts - max 2, super cleaned
            fact_summary = ""
            if topic in filtered_facts:
                facts = filtered_facts[topic][:2]
                all_facts.extend(facts)
                cleaned = []
                for f in facts:
                    if ':' in f:
                        cf = f.split(':', 1)[1].strip()
                    else:
                        cf = f
                    # Remove topic name and common words
                    cf = re.sub(r'(?i)' + re.escape(topic) + r"[\w\s]*", "", cf).strip()
                    cf = re.sub(r'^(is|was|has|the|a)\s+', '', cf, flags=re.IGNORECASE)
                    if cf and len(cf) > 2 and cf not in cleaned:
                        cleaned.append(cf)
                if cleaned:
                    fact_summary = " | ".join(cleaned)
            
            # Build: "Topic: Take | Fact1 | Fact2"
            if take_summary or fact_summary:
                parts.append(f"{topic}: {take_summary} | {fact_summary}".strip(" |"))
        
        # Add 1-2 relations
        if entity_names:
            graph_data = self.graph_walk(entity_names[:1], max_edges=2)
            if graph_data:
                rels = [f"{g['relation']}->{g['target']}" for g in graph_data[:2]]
                parts.append("Rel: " + ", ".join(rels))
        
        final_context = " ".join(parts)
        
        if len(final_context) > max_total_chars:
            final_context = final_context[:max_total_chars-3] + "..."
        
        return {
            "context_str": final_context,  # ONE LINE, NO NEWLINES
            "facts": all_facts,
            "takes": all_takes,
            "topics": entity_names
        }

if __name__ == "__main__":
    kb = KnowledgeBase("D:/AI_Training/chroma_db", "neuro_knowledge")
    context = kb.hybrid_search("Hey, do you know Pewdiepie?")
    #print(context)
        
        