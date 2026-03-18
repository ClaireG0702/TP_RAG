import streamlit as st
from dotenv import load_dotenv
import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from openai import OpenAI

# Configuration
load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")
model = "openrouter/hunter-alpha"

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Minecraft RAG Assistant",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("⛏️ Minecraft RAG Assistant")
st.markdown("*Pose des questions sur Minecraft et obtiens des réponses basées sur des documents.*")

# ============================================================
# LOAD VECTORSTORE
# ============================================================

@st.cache_resource
def load_vectorstore():
    """Charge le vectorstore une seule fois"""
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local("faiss_index", embedding_model, allow_dangerous_deserialization=True)
    return vectorstore

vectorstore = load_vectorstore()

# ============================================================
# FUNCTIONS
# ============================================================

def retrieve_chunks(query, k=3):
    """Récupère les chunks pertinents"""
    return vectorstore.similarity_search(query, k=k)


def generate_response(question, chunks):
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
        return f"❌ Erreur: {str(e)}"


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("⚙️ Configuration")
    
    k = st.slider("Nombre de chunks à récupérer:", min_value=1, max_value=10, value=3)
    
    st.markdown("---")
    st.markdown("### ℹ️ À propos")
    st.markdown("""
    Ce système utilise **RAG (Retrieval-Augmented Generation)** pour répondre à vos questions sur Minecraft.
    
    **Processus:**
    1. 🔍 **Retrieval** - Trouve les documents pertinents
    2. 🧠 **Generation** - Utilise un LLM pour générer une réponse
    """)
    
    st.markdown("---")
    st.markdown(f"📊 **Modèle:** {model}")

# ============================================================
# MAIN CONTENT
# ============================================================

# Onglets
tab1, tab2 = st.tabs(["💬 Assistant", "🔍 Retrieval"])

with tab1:
    # Zone de question
    user_query = st.text_input(
        "❓ Pose ta question sur Minecraft:",
        placeholder="Ex: How to craft a diamond sword?",
        label_visibility="collapsed"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        submit_button = st.button("🚀 Rechercher et générer", use_container_width=True)
    with col2:
        clear_button = st.button("🗑️ Effacer", use_container_width=True)
    
    if clear_button:
        st.rerun()
    
    if submit_button and user_query:
        with st.spinner("⏳ Récupération des documents pertinents..."):
            chunks = retrieve_chunks(user_query, k=k)
        
        st.success(f"✅ {len(chunks)} documents trouvés")
        
        # Afficher les chunks récupérés
        with st.expander("📚 Documents pertinents (Retrieval)"):
            for i, chunk in enumerate(chunks, 1):
                st.markdown(f"**Document {i}** - *{chunk.metadata.get('source', 'Unknown')}*")
                st.write(chunk.page_content[:200] + "..." if len(chunk.page_content) > 200 else chunk.page_content)
                st.divider()
        
        # Générer la réponse
        with st.spinner("🧠 Génération de la réponse..."):
            response = generate_response(user_query, chunks)
        
        st.markdown("---")
        st.subheader("✨ Réponse du RAG")
        st.markdown(response)

with tab2:
    st.subheader("🔍 Exploration du Retrieval")
    
    exploration_query = st.text_input(
        "Requête de test:",
        placeholder="Ex: How to find diamonds?",
        key="exploration"
    )
    
    exploration_k = st.slider("Nombre de résultats:", min_value=1, max_value=10, value=5, key="exp_k")
    
    if exploration_query:
        results = retrieve_chunks(exploration_query, k=exploration_k)
        
        st.success(f"Found {len(results)} relevant documents")
        
        for i, chunk in enumerate(results, 1):
            with st.container(border=True):
                st.markdown(f"### 📄 Résultat {i}")
                st.markdown(f"**Source:** `{chunk.metadata.get('source', 'Unknown')}`")
                st.markdown(f"**Contenu:**")
                st.write(chunk.page_content)

# Footer
st.markdown("---")
st.markdown("Made with ❤️ using LangChain, FAISS & Streamlit")