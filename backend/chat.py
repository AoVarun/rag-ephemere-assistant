import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. CONFIGURATION
load_dotenv()

# Configuration des embeddings (doit être identique à ingestion.py)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Configuration de la base de données
db_url = os.getenv("DATABASE_URL")
if db_url and db_url.startswith("postgresql://"):
    db_url = db_url.replace("postgresql://", "postgresql+psycopg://")

vector_store = PGVector(
    embeddings=embeddings,
    collection_name="assistant_docs",
    connection=db_url,
    use_jsonb=True,
)

# 2. PRÉPARATION DU CERVEAU (LLM)
llm = ChatGoogleGenerativeAI(model="models/gemini-flash-latest", temperature=0)

# 3. LE SYSTEM PROMPT (LES RÈGLES DU JEU)
template = """
Tu es un assistant technique spécialisé. Utilise uniquement les extraits de documents fournis ci-dessous pour répondre à la question. 

RÈGLES STRICTES :
1. Si la réponse n'est pas dans le contexte, dis clairement que tu ne sais pas. N'invente rien.
2. Reste professionnel et concis.
3. Cite toujours le document et la page si possible.

CONTEXTE :
{context}

QUESTION : 
{question}

RÉPONSE :
"""
prompt = ChatPromptTemplate.from_template(template)

# 4. LA LOGIQUE DE L'ASSISTANT
def format_docs(docs):
    """Prépare le texte des documents pour le prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

def ask_assistant(question: str):
    # Le Retriever va chercher les 4 morceaux les plus proches de la question
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    # Récupération des documents pour pouvoir afficher les sources après
    relevant_docs = retriever.invoke(question)
    
    # Construction de la chaîne de décision (LCEL)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # Exécution
    response = chain.invoke(question)
    return response 
    
    # AFFICHAGE PROPRE
    print("\n" + "="*50)
    print(f" RÉPONSE :\n{response}")
    print("="*50)
    print(" SOURCES UTILISÉES :")
    
    # On dédoublonne les sources pour ne pas afficher 4 fois la même page
    sources = set()
    for doc in relevant_docs:
        source_info = f"- {doc.metadata.get('source', 'Inconnu')} (Page {doc.metadata.get('page', '?') + 1})"
        sources.add(source_info)
    
    for s in sources:
        print(s)
    print("="*50 + "\n")

if __name__ == "__main__":
    print("👋 Assistant prêt ! Pose-moi une question sur tes documents (ou tape 'exit').")
    while True:
        user_query = input(" Ta question : ")
        if user_query.lower() in ['exit', 'quit']:
            break
        ask_assistant(user_query)