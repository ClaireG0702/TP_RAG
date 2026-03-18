# ⛏️ Minecraft RAG System

Un système **Retrieval-Augmented Generation (RAG)** pour répondre à des questions sur Minecraft en utilisant des documents comme source de vérité.

## 🏗️ Architecture du projet

```
┌─────────────────────────────────────────────────────────────┐
│                         UTILISATEUR                          │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ↓
        ┌────────────────────────┐
        │   QUESTION UTILISATEUR  │
        └────────────────────────┘
                     │
        ┌────────────┴────────────┐
        │                         │
        ↓                         ↓
   ┌─────────────┐        ┌─────────────────┐
   │  RETRIEVAL  │        │    EMBEDDINGS   │
   │  (FAISS)    │◄───────┤  (Sentence      │
   │             │        │   Transformers) │
   └─────────────┘        └─────────────────┘
        │
        ↓
   ┌──────────────────┐
   │  DOCUMENTS       │
   │  PERTINENTS      │
   └──────────────────┘
        │
        ├─────────────────┐
        │                 │
        ↓                 ↓
   ┌────────────┐    ┌──────────────┐
   │  CONTEXT   │    │   QUESTION   │
   └────────────┘    └──────────────┘
        │                 │
        └────────┬────────┘
                 ↓
        ┌────────────────────┐
        │  LLM (OpenRouter)  │
        └────────────────────┘
                 │
                 ↓
        ┌────────────────────┐
        │      RÉPONSE       │
        └────────────────────┘
                 │
                 ↓
        ┌────────────────────┐
        │    UTILISATEUR     │
        └────────────────────┘
```

## 📦 Installation

### Prérequis

- Python 3.8+
- pip

### Étapes d'installation

1. **Cloner ou télécharger le projet**

```bash
cd ton_projet
```

2. **Créer un environnement virtuel**

```bash
python -m venv venv
source venv/bin/activate
```

3. **Installer les dépendances**

```bash
pip install -r requirements.txt
```

4. **Configurer les variables d'environnement**

Créer un fichier `.env` à la racine du projet :

```
OPENROUTER_API_KEY=sk_your_api_key_here
```

Pour obtenir une clé OpenRouter :

- Aller sur https://openrouter.ai/keys
- Créer une clé API
- La coller dans le `.env`

## 🚀 Lancer le projet

### Option 1 : Setup initial (à faire une seule fois)

```bash
python rag.py
```

**Ce qu'il fait :**

1. Charge les fichiers depuis `corpus/`
2. Divise les documents en chunks
3. Crée les embeddings
4. Stocke dans FAISS (`faiss_index/`)
5. Teste une requête exemple

### Option 2 : Évaluer la qualité du RAG

```bash
python rag_evaluation.py
```

**Ce qu'il fait :**

1. Teste 5 paires (question, réponse attendue)
2. Évalue la pertinence du retrieval
3. Utilise un LLM comme juge pour noter les réponses
4. Affiche un score moyen

### Option 3 : RAG avec reranking (meilleure qualité)

```bash
python rag_with_reranking.py
```

**Ce qu'il fait :**

1. Récupère 10 documents avec FAISS (rapide)
2. Les re-classe avec un CrossEncoder (précis)
3. Sélectionne les 3 meilleurs
4. Génère une réponse plus pertinente

### Option 4 : Interface web interactive 🎨

```bash
streamlit run app.py
```

**Ouvre automatiquement une interface dans ton navigateur :**

- 💬 Onglet "Assistant" : Pose des questions
- 🔍 Onglet "Retrieval" : Explore les documents
- ⚙️ Contrôles : Ajuste les paramètres

## 📁 Structure du projet

```
.
├── README.md                 # Ce fichier
├── requirements.txt          # Dépendances
├── .env                      # Variables d'environnement (à créer)
│
├── rag.py                    # RAG de base (lance en premier)
├── rag_evaluation.py         # Évaluation du RAG
├── rag_with_reranking.py    # RAG amélioré avec reranking
├── app.py                    # Interface Streamlit
│
├── corpus/                   # Tes fichiers Minecraft (*.txt)
│   ├── minecraft_survie/
│   │   ├── Crafting.txt
│   │   ├── Sword.txt
│   │   └── ...
│   └── ...
│
└── faiss_index/              # Base vectorielle (créée automatiquement)
    ├── index.faiss
    └── index.pkl
```

## 🛠️ Technologies utilisées

| Composant           | Technologie                              | Rôle                                        |
| ------------------- | ---------------------------------------- | ------------------------------------------- |
| **Embeddings**      | Sentence-Transformers (all-MiniLM-L6-v2) | Vectorisation des textes (384 dimensions)   |
| **Vectorstore**     | FAISS                                    | Stockage et recherche efficace des vecteurs |
| **Text Processing** | LangChain                                | Chargement et splitting des documents       |
| **LLM**             | OpenRouter API                           | Génération de réponses                      |
| **Reranking**       | CrossEncoder                             | Re-classement des résultats de recherche    |
| **Web UI**          | Streamlit                                | Interface interactive                       |

## 📚 Ressources

- [OpenRouter](https://openrouter.ai/) - API LLM
- [LangChain](https://python.langchain.com/) - Framework RAG
- [FAISS](https://faiss.ai/) - Recherche vectorielle
- [Sentence-Transformers](https://www.sbert.net/) - Embeddings
- [Streamlit](https://streamlit.io/) - Interface web
- [RAG Best Practices](https://docs.llamaindex.ai/en/stable/optimizing/)

## 🎓 Apprentissage

Ce projet couvre les concepts clés du RAG :

- ✅ Vectorisation et embeddings
- ✅ Recherche sémantique
- ✅ Retrieval-Augmented Generation
- ✅ Prompt engineering
- ✅ Évaluation de systèmes IA
- ✅ Reranking et optimisation
- ✅ Interfaces web (Streamlit)

## 👤 Auteur

Projet réalisé dans le cadre d'un cours d'IA à l'IMAC.

---

**Besoin d'aide ?** Vérifiez d'abord le dépannage ci-dessus ! 🚀
