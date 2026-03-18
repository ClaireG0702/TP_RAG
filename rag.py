from dotenv import load_dotenv
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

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
    print(f"\n  {'─'*55}")
    print(f"  Résultat {i}:")
    print(f"  {'─'*55}")
    print(f"  {chunk.page_content[:150]}...")
    print(f"  Source: {chunk.metadata.get('source', 'Unknown')}")