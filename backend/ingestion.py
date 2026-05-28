import time
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

# Chargement des clés API et de l'URL de la base
load_dotenv()

def ingest_pdf(file_path: str, collection_name: str = "assistant_docs"):
    print(f"Début de l'ingestion du fichier : {file_path}")
    
    # Vérification de l'existence du fichier
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Le fichier '{file_path}' est introuvable.")
        
    # ==========================================
    # 1. CHARGEMENT DU PDF ET DES MÉTADONNÉES
    # ==========================================
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    print(f"PDF chargé : {len(documents)} pages lues.")

    # ==========================================
    # 2. DÉCOUPAGE INTELLIGENT (CHUNKING)
    # ==========================================
    # Le RecursiveCharacterTextSplitter essaie de couper d'abord par paragraphes (\n\n), 
    # puis par lignes (\n), puis par phrases (.), pour ne pas casser le sens.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,      # Nombre maximum de caractères par morceau
        chunk_overlap=200,    # Chevauchement pour garder le contexte entre deux morceaux
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Texte découpé en {len(chunks)} morceaux intelligents (chunks).")

    # ==========================================
    # 3. INITIALISATION DES EMBEDDINGS GEMINI
    # ==========================================
    # "text-embedding-004" est le modèle Google le plus performant pour le RAG
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    # ==========================================
    # 4. STOCKAGE DANS POSTGRESQL (PGVECTOR)
    # ==========================================
    db_url = os.getenv("DATABASE_URL")
    
    # LangChain-Postgres a besoin du driver psycopg explicitement via SQLAlchemy
    if db_url and db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg://")

    print("Génération des embeddings et sauvegarde en base (cela peut prendre quelques secondes)...")
    
    # Initialisation de la Vector Store
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=db_url,
        use_jsonb=True, # Indispensable pour stocker et filtrer les métadonnées efficacement
    )
    
    # On réduit à 15 morceaux par paquet
    batch_size = 15  
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        
        # Tentative d'envoi avec gestion d'erreur immédiate
        try:
            vector_store.add_documents(batch)
            print(f"Paquet {i//batch_size + 1} envoyé...")
        except Exception as e:
            print(f"Erreur sur ce paquet, pause de 60s avant de retenter...")
            time.sleep(60)
            vector_store.add_documents(batch) # Deuxième tentative
            print(f"Paquet {i//batch_size + 1} envoyé après repos.")

        # Pause systématique de 15 secondes entre chaque petit paquet
        if i + batch_size < len(chunks):
            print("Repos technique (15s)...")
            time.sleep(15)
    
    print("Ingestion terminée avec succès ! Ta base vectorielle est à jour.")

if __name__ == "__main__":
    # Point d'entrée pour tester le script localement.
    # Crée un dossier "data" dans "backend" et mets-y un petit PDF nommé "test.pdf"
    fichier_a_tester = "data/OriginesPersonnagesLoL.pdf" 
    
    # Décommente la ligne ci-dessous pour lancer l'ingestion quand tu auras un fichier
    ingest_pdf(fichier_a_tester)