from dotenv import load_dotenv
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from openai import OpenAI

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")
model = "openrouter/hunter-alpha"

# ============================================================
# SETUP - Charger le vectorstore pré-entraîné
# ============================================================

print("[...] Chargement du vectorstore FAISS...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.load_local("faiss_index", embedding_model, allow_dangerous_deserialization=True)
print("[OK] Vectorstore chargé")


# ============================================================
# RETRIEVAL & GÉNÉRATION
# ============================================================

def retrieve_relevant_chunks(query, vectorstore, k=3):
    """Récupère les K chunks les plus pertinents"""
    results = vectorstore.similarity_search(query, k=k)
    return results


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


def evaluate_retrieval(question, chunks, test_answer):
    """Évalue si les chunks contiennent l'information nécessaire"""
    context = " ".join([chunk.page_content.lower() for chunk in chunks])
    
    # Extraire les mots-clés importants de la réponse attendue
    keywords = test_answer.lower().split()
    found_keywords = sum(1 for kw in keywords if len(kw) > 3 and kw in context)
    relevance_score = found_keywords / len([k for k in keywords if len(k) > 3]) if keywords else 0
    
    return relevance_score


def evaluate_generation_with_llm(question, expected_answer, rag_answer, api_key):
    """Utilise un LLM comme juge pour évaluer la réponse"""
    
    eval_prompt = f"""Compare ces deux réponses et donne une note de 1 à 5 :

**Question:** {question}

**Réponse attendue:** {expected_answer}

**Réponse du RAG:** {rag_answer}

Réponds UNIQUEMENT avec:
- Note (1=hors sujet, 5=parfait)
- Justification courte"""

    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": eval_prompt}
            ],
            temperature=0.5,
            max_tokens=256,
        )
        
        return response.choices[0].message.content
            
    except Exception as e:
        return f"[ERROR] {e}"


# ============================================================
# IV) ÉVALUATION DU RAG
# ============================================================

# Dataset de test : 5 paires (question, réponse attendue)
test_dataset = [
    {
        "question": "How do you craft a wooden pickaxe?",
        "expected_answer": "A wooden pickaxe is crafted using 3 wooden planks in the top row and 2 sticks in the middle and bottom center of a crafting table."
    },
    {
        "question": "What are the best materials for a sword?",
        "expected_answer": "Netherite swords are the strongest, followed by diamond, iron, stone, and wood swords."
    },
    {
        "question": "How to make armor in Minecraft?",
        "expected_answer": "Armor is crafted by arranging materials (leather, iron, diamond, netherite) in a specific pattern on the crafting table."
    },
    {
        "question": "What is the crafting recipe for a furnace?",
        "expected_answer": "A furnace is crafted by placing 8 cobblestone blocks in a square pattern around the center of a crafting table."
    },
    {
        "question": "How to find and mine diamonds?",
        "expected_answer": "Diamonds are found deep underground (Y-level below 0), typically near bedrock, and require an iron or better pickaxe to mine."
    }
]

print(f"\n{'='*70}")
print("IV) ÉVALUATION DU RAG")
print(f"{'='*70}")

results = []

for i, test_case in enumerate(test_dataset, 1):
    question = test_case["question"]
    expected_answer = test_case["expected_answer"]
    
    print(f"\n{'─'*70}")
    print(f"Test {i}/{len(test_dataset)}")
    print(f"{'─'*70}")
    print(f"Question: {question}")
    
    # RETRIEVAL
    print(f"\n[...] Retrieval...")
    chunks = retrieve_relevant_chunks(question, vectorstore, k=3)
    retrieval_score = evaluate_retrieval(question, chunks, expected_answer)
    print(f"[OK] Score de pertinence des chunks: {retrieval_score:.2%}")
    
    # GÉNÉRATION
    print(f"[...] Génération de la réponse...")
    rag_answer = generate_response(question, chunks, api_key)
    if rag_answer:
        print(f"[OK] Réponse générée")
    else:
        print(f"[ERROR] Impossible de générer la réponse")
        continue
    
    # ÉVALUATION AVEC LLM
    print(f"[...] Évaluation avec LLM-as-juge...")
    eval_result = evaluate_generation_with_llm(question, expected_answer, rag_answer, api_key)
    print(f"[OK] Évaluation:")
    print(f"{eval_result}")
    
    results.append({
        "question": question,
        "retrieval_score": retrieval_score,
        "rag_answer": rag_answer[:100] + "..." if len(rag_answer) > 100 else rag_answer,
        "evaluation": eval_result
    })

# RÉSUMÉ
print(f"\n{'='*70}")
print("RÉSUMÉ DE L'ÉVALUATION")
print(f"{'='*70}")
avg_retrieval = sum(r["retrieval_score"] for r in results) / len(results)
print(f"\nScore moyen de retrieval: {avg_retrieval:.2%}")
print(f"Tests complétés: {len(results)}/{len(test_dataset)}")