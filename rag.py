from dotenv import load_dotenv
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

# Étape 1 & 2: Charger et splitter les documents
loader = DirectoryLoader(
    "corpus/",
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)
documents = loader.load()
print(f"[OK] {len(documents)} fichiers chargés")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)
chunks = splitter.split_documents(documents)
print(f"[OK] {len(chunks)} chunks créés")

# Étape 3: Vectoriser les chunks avec SentenceTransformer
print("[...] Chargement du modèle all-MiniLM-L6-v2...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("[OK] Modèle chargé")

# Extraire le texte de chaque chunk et générer les embeddings
chunk_texts = [chunk.page_content for chunk in chunks]
embeddings = model.encode(chunk_texts, show_progress_bar=True)

print(f"[OK] {len(embeddings)} embeddings générés")
print(f"[OK] Dimension des vecteurs: {embeddings[0].shape[0]}")

# Afficher quelques informations
print(f"\nRésumé:")
print(f"  - Nombre de chunks: {len(chunks)}")
print(f"  - Nombre d'embeddings: {len(embeddings)}")
print(f"  - Dimension des embeddings: {embeddings[0].shape[0]}")
print(f"  - Exemple du premier embedding (5 premières valeurs): {embeddings[0][:5]}")