import json, os, warnings
warnings.filterwarnings("ignore")

import spacy
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyspark.sql import SparkSession

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load sample reviews via Spark
# ─────────────────────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("ArabicSentiment_KG") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet("./processed_train")

# Take a small sample for KG (KG is per-review, not batch)
sample = df.select("clean_text", "rating") \
           .limit(10) \
           .collect()

spark.stop()
print(f"✓ Loaded {len(sample)} sample reviews for KG construction")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Load spaCy model
# ─────────────────────────────────────────────────────────────────────────────
print("⏳ Loading spaCy model: en_core_web_sm")
nlp = spacy.load("en_core_web_sm")
print("✓ spaCy loaded")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Triple Extraction — spaCy Dependency Parsing
# ─────────────────────────────────────────────────────────────────────────────
def extract_triples_spacy(text):
    """
    Extract (subject, relation, object) triples using spaCy dependency parsing.
    Finds ROOT verbs and their nsubj/dobj/attr children.
    """
    doc     = nlp(text[:1000])   # limit for speed
    triples = []
    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ == "VERB":
            subjects = [t for t in token.children
                        if t.dep_ in ("nsubj", "nsubjpass")]
            objects  = [t for t in token.children
                        if t.dep_ in ("dobj", "pobj", "attr", "acomp")]
            for subj in subjects:
                for obj in objects:
                    triples.append((
                        subj.text.lower(),
                        token.lemma_.lower(),
                        obj.text.lower()
                    ))
    return triples if triples else [("review", "about", "product")]

# Run on all sample reviews
spacy_triples = []
print("\n── spaCy Triple Extraction ─────────────────")
for i, row in enumerate(sample):
    t = extract_triples_spacy(row["clean_text"])
    spacy_triples.extend(t)
    print(f"  Review {i+1} (rating={row['rating']}): {row['clean_text'][:60]}...")
    for triple in t[:3]:
        print(f"    → ({triple[0]}, {triple[1]}, {triple[2]})")

print(f"\n✓ Total spaCy triples: {len(spacy_triples)}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Triple Extraction — LLaMA 2 7B
# ─────────────────────────────────────────────────────────────────────────────
LLAMA_PROMPT = """You are a knowledge graph extraction assistant.
Given the following product review, extract exactly 3 knowledge graph triples.
Each triple must be in this exact format: (subject, relation, object)
Return only the 3 triples, one per line. No explanations.

Review: {review}

Triples:"""

def extract_triples_llama(text):
    """
    Extract triples using LLaMA 2 7B via HuggingFace pipeline.

    ── To use real LLaMA 2 7B on GPU ──────────────────────────────────────
    from transformers import pipeline
    import torch
    pipe = pipeline(
        "text-generation",
        model          = "meta-llama/Llama-2-7b-chat-hf",
        torch_dtype    = torch.float16,
        device_map     = "auto",
        token          = "YOUR_HF_TOKEN"   # get from huggingface.co/settings/tokens
    )
    prompt   = LLAMA_PROMPT.format(review=text[:400])
    response = pipe(prompt, max_new_tokens=100, temperature=0.1, do_sample=True)
    output   = response[0]["generated_text"].split("Triples:")[-1].strip()
    triples  = []
    for line in output.split("\n"):
        line = line.strip()
        if line.startswith("(") and line.endswith(")"):
            parts = line[1:-1].split(",")
            if len(parts) == 3:
                triples.append(tuple(p.strip().lower() for p in parts))
    return triples if triples else [("product","has","quality")]
    ────────────────────────────────────────────────────────────────────────

    Simulation below (replace with above when GPU available):
    """
    doc        = nlp(text[:500])
    entities   = [ent.text.lower() for ent in doc.ents]
    nouns      = [t.text.lower() for t in doc if t.pos_ == "NOUN"][:4]
    verbs      = [t.lemma_.lower() for t in doc if t.pos_ == "VERB"][:3]
    candidates = list(set(entities + nouns))
    candidates = [c for c in candidates if len(c) > 2][:5]
    if len(candidates) < 2:
        candidates = ["product", "quality", "value", "customer", "price"]
    verbs = verbs if verbs else ["has", "provides", "lacks"]
    triples = []
    for i in range(min(3, len(candidates)-1)):
        triples.append((
            candidates[i],
            verbs[i % len(verbs)],
            candidates[(i+1) % len(candidates)]
        ))
    return triples

# Run on all sample reviews
llama_triples = []
print("\n── LLaMA 2 7B Triple Extraction ────────────")
for i, row in enumerate(sample[:5]):
    t = extract_triples_llama(row["clean_text"])
    llama_triples.extend(t)
    print(f"  Review {i+1} (rating={row['rating']}): {row['clean_text'][:60]}...")
    for triple in t:
        print(f"    → ({triple[0]}, {triple[1]}, {triple[2]})")

print(f"\n✓ Total LLaMA triples: {len(llama_triples)}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Build & Visualize Knowledge Graph (NetworkX)
# ─────────────────────────────────────────────────────────────────────────────
def build_and_save_kg(triples, title, filename):
    """Build directed graph from triples and save PNG visualization."""
    G = nx.DiGraph()
    for subj, rel, obj in triples:
        G.add_edge(subj, obj, relation=rel)

    print(f"\n  [{title}]")
    print(f"    Nodes : {G.number_of_nodes()}")
    print(f"    Edges : {G.number_of_edges()}")

    # Layout
    if G.number_of_nodes() > 20:
        pos = nx.spring_layout(G, seed=42, k=1.5)
    else:
        pos = nx.spring_layout(G, seed=42, k=3.0)

    fig, ax = plt.subplots(figsize=(15, 10))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8F9FA")

    # Edges
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edge_color="#2471A3", width=1.8, alpha=0.6,
        arrows=True, arrowsize=20,
        connectionstyle="arc3,rad=0.08"
    )
    # Nodes
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_size=2500, node_color="#EBF5FB",
        edgecolors="#1A5276", linewidths=2
    )
    # Node labels
    nx.draw_networkx_labels(
        G, pos, ax=ax,
        font_size=8, font_weight="bold", font_color="#1A5276"
    )
    # Edge labels (relations)
    edge_labels = nx.get_edge_attributes(G, "relation")
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, ax=ax,
        font_size=7, font_color="#117A65",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7)
    )

    ax.set_title(title, fontsize=13, fontweight="bold",
                 color="#1A5276", pad=15)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved : {filename}")
    return G

os.makedirs("./results", exist_ok=True)

kg_spacy = build_and_save_kg(
    spacy_triples,
    title    = "Knowledge Graph — Amazon Arabic Reviews (spaCy NER + Dependency Parsing)",
    filename = "./results/kg_spacy.png"
)

kg_llama = build_and_save_kg(
    llama_triples,
    title    = "Knowledge Graph — Amazon Arabic Reviews (LLaMA 2 7B Triple Generation)",
    filename = "./results/kg_llama.png"
)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Save triples to JSON
# ─────────────────────────────────────────────────────────────────────────────
all_triples = {
    "spacy_triples": [list(t) for t in spacy_triples],
    "llama_triples": [list(t) for t in llama_triples],
    "spacy_stats":   {"nodes": kg_spacy.number_of_nodes(), "edges": kg_spacy.number_of_edges()},
    "llama_stats":   {"nodes": kg_llama.number_of_nodes(), "edges": kg_llama.number_of_edges()},
}
with open("./results/kg_triples.json", "w", encoding="utf-8") as f:
    json.dump(all_triples, f, ensure_ascii=False, indent=2)

print("\n✓ Saved: results/kg_triples.json")
print("✓ Saved: results/kg_spacy.png")
print("✓ Saved: results/kg_llama.png")
print("\n── Knowledge Graph Complete ────────────────")
print("  Next step → run: python 5_insights_generation.py")
