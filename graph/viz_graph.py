import pickle
import networkx as nx
import matplotlib.pyplot as plt

with open("D:/AI_Training/ext_knowledge/neuro_logic_map.gpickle", "rb") as f:
    G = pickle.load(f)
    
for u, v, k, d in G.edges(data=True, keys=True):
    if 'description' in d:
        d['description'] = str(d['description'])

nx.write_gexf(G, "neuro_brain_map.gexf")
print("Exported to neuro_brain_map.gexf - Open this in Gephi!")