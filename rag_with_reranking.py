from dotenv import load_dotenv
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from openai import OpenAI

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")
model = "openrouter/hunter-alpha"

# ============================================================
# LOAD VECTORSTORE
# ============================================================

print("[...] Chargement du vectorstore FAISS...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.load_local("faiss_index", embedding_model, allow_dangerous_deserialization=True)
print("[OK] Vectorstore chargé")

# ============================================================
# RERANKER
# ============================================================

print("[...] Chargement du reranker CrossEncoder...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("[OK] Reranker chargé")


# ============================================================
# RETRIEVAL AVEC RERANKING
# ============================================================

def retrieve_with_reranking(query, vectorstore, reranker, initial_k=10, final_k=3):
    """
    Retrieval en deux étapes:
    1. Récupère initial_k documents avec FAISS (rapide)
    2. Les re-classe avec CrossEncoder (plus précis)
    3. Retourne les final_k meilleurs
    """
    print(f"\n[...] Retrieval initial avec FAISS (K={initial_k})...")
    initial_results = vectorstore.similarity_search(query, k=initial_k)
    print(f"[OK] {len(initial_results)} documents trouvés")
    
    # Calculer les scores de reranking
    print(f"[...] Reranking avec CrossEncoder...")
    scores = reranker.predict([[query, doc.page_content] for doc in initial_results])
    
    # Trier par score décroissant
    ranked_results = sorted(zip(initial_results, scores), key=lambda x: x[1], reverse=True)
    
    # Garder les final_k meilleurs
    final_results = [doc for doc, score in ranked_results[:final_k]]
    
    print(f"[OK] {len(final_results)} documents sélectionnés après reranking")
    print(f"[OK] Scores de reranking: {[f'{score:.3f}' for score, _ in sorted(enumerate([s for _, s in ranked_results[:final_k]]), key=lambda x: x[1], reverse=True)]}")
    
    return final_results


# ============================================================
# GÉNÉRATION
# ============================================================

def generate_response(question, chunks, api_key):
    """Génère une réponse avec OpenRouter"""
    context = "\n\n".join([f"- {chunk.page_content}" for chunk in chunks])
    
    system_prompt = """Tu es un expert en Minecraft. 
Réponds à la question de manière concise et claire en utilisant le format Markdown."""

    user_prompt = f"""Réponds à la question

{question}

avec les informations suivantes:

{context}"""

    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            top_p=0.9,
            max_tokens=1024,
        )
        
        return response.choices[0].message.content
            
    except Exception as e:
        print(f"[ERROR] {e}")
        return None


# ============================================================
# TEST DU SYSTÈME AVEC RERANKING
# ============================================================

print(f"\n{'='*70}")
print("RAG avec RERANKING")
print(f"{'='*70}")

test_queries = [
    "How to craft tools and weapons?",
    "What are the best materials for mining?",
    "How to find diamonds?",
    "How to build a furnace?",
]

for query in test_queries:
    print(f"\n{'='*70}")
    print(f"Question: {query}")
    print(f"{'='*70}")
    
    # Retrieval avec reranking
    chunks = retrieve_with_reranking(query, vectorstore, reranker, initial_k=10, final_k=3)
    
    # Afficher les chunks
    print(f"\n[OK] Chunks finaux sélectionnés:")
    for i, chunk in enumerate(chunks, 1):
        print(f"\n  {i}. {chunk.metadata.get('source', 'Unknown')}")
        print(f"     {chunk.page_content[:100]}...")
    
    # Génération
    print(f"\n[...] Génération de la réponse...")
    response = generate_response(query, chunks, api_key)
    
    if response:
        print(f"\n[OK] Réponse générée:")
        print(f"{response[:300]}...")
    else:
        print(f"[ERROR] Impossible de générer la réponse")

print(f"\n{'='*70}")
print("✅ Évaluation terminée")
print(f"{'='*70}")