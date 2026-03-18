from dotenv import load_dotenv
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from openai import OpenAI

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

# ============================================================
# I) INGESTION — Préparation des données
# ============================================================

# Étape 1 & 2: Charger et splitter les documents
print("[...] Chargement des fichiers...")
loader = DirectoryLoader(
    "corpus/",
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)
documents = loader.load()
print(f"[OK] {len(documents)} fichiers chargés")

print("[...] Splitting des documents...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)
chunks = splitter.split_documents(documents)
print(f"[OK] {len(chunks)} chunks créés")

# Étape 3 & 4: Vectoriser et stocker dans FAISS
print("[...] Création des embeddings et stockage dans FAISS...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embedding_model)
print(f"[OK] Base vectorielle FAISS créée")

# Sauvegarder la base vectorielle pour une utilisation ultérieure
vectorstore.save_local("faiss_index")
print(f"[OK] Base vectorielle sauvegardée dans 'faiss_index/'")

# Afficher des informations
print(f"\nRésumé:")
print(f"  - Nombre de fichiers: {len(documents)}")
print(f"  - Nombre de chunks: {len(chunks)}")
print(f"  - Embeddings stockés dans FAISS: ✅")
print(f"  - Index sauvegardé: faiss_index/")

import requests
import json

# ============================================================
# II) RETRIEVAL — Recherche d'information
# ============================================================

def retrieve_relevant_chunks(query, vectorstore, k=3):
    """
    Récupère les K chunks les plus pertinents pour une requête donnée.
    
    Étapes:
    1. Vectoriser la question avec le même modèle d'embeddings
    2. Chercher les vecteurs les plus proches dans FAISS (similarité cosinus)
    3. Récupérer les K meilleurs chunks
    """
    print(f"[...] Vectorisation de la requête: '{query}'")
    
    # Étape 1 & 2: Vectoriser et chercher les vecteurs proches
    results = vectorstore.similarity_search(query, k=k)
    
    print(f"[OK] {len(results)} chunks pertinents trouvés")
    return results


# Test de retrieval
print(f"\n{'='*60}")
print("II) RETRIEVAL — Recherche d'information")
print(f"{'='*60}")

query = "How to craft tools and weapons?"
relevant_chunks = retrieve_relevant_chunks(query, vectorstore, k=3)

print(f"\n[OK] Top 3 résultats pour la requête: '{query}'")
for i, chunk in enumerate(relevant_chunks, 1):
    print(f"\n{'─'*55}")
    print(f"  Source: {chunk.metadata.get('source', 'Unknown')}")


# ============================================================
# III) GÉNÉRATION — Génération de la réponse avec LLM
# ============================================================
 
def generate_response(question, chunks, api_key, model="openrouter/hunter-alpha"):
    """
    Construit un prompt avec la question et les chunks récupérés,
    puis l'envoie à OpenRouter via le client OpenAI.
    
    Étapes:
    1. Construire le prompt avec rôle, contexte et style
    2. Envoyer à OpenRouter via OpenAI client
    3. Retourner la réponse générée
    """
    
    # Formater les chunks en texte
    context = "\n\n".join([f"- {chunk.page_content}" for chunk in chunks])
    
    # Construire le prompt avec rôle, style et format
    system_prompt = """Tu es un expert en Minecraft. 
Réponds à la question de manière concise et claire en utilisant le format Markdown."""
 
    user_prompt = f"""Réponds à la question
 
{question}
 
avec les informations suivantes:
 
{context}"""
 
    print(f"\n{'='*60}")
    print("III) GÉNÉRATION — Génération de la réponse avec LLM")
    print(f"{'='*60}")
    print(f"\n[...] Initialisation du client OpenRouter...")
    print(f"[...] Modèle utilisé: {model}")
    
    try:
        # Vérifier que la clé API est disponible
        if not api_key:
            print(f"[ERROR] Clé API OpenRouter non trouvée. Vérifie ton .env")
            return None
        
        # Créer le client OpenAI pour OpenRouter
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        
        print(f"[...] Envoi du prompt à OpenRouter...")
        
        # Appeler le modèle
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
        
        # Extraire la réponse
        answer = response.choices[0].message.content
        print(f"[OK] Réponse générée par le LLM")
        return answer
            
    except Exception as e:
        print(f"[ERROR] Erreur lors de l'appel à OpenRouter: {e}")
        return None
 
 
# Test de génération
print(f"\n{'='*60}")
print("Test du système RAG complet")
print(f"{'='*60}")
 
user_query = "How to craft tools and weapons?"
print(f"\n👤 Question de l'utilisateur: {user_query}")
 
# Retrieval
retrieved_chunks = retrieve_relevant_chunks(user_query, vectorstore, k=3)
 
# Generation
response = generate_response(user_query, retrieved_chunks, api_key)
 
if response:
    print(f"\n{'='*60}")
    print("Réponse du système RAG")
    print(f"{'='*60}")
    print(f"\n{response}")
 