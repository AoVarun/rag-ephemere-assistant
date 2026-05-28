import psycopg
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import os
import shutil
from dotenv import load_dotenv

# Importations LangChain corrigées
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

app = FastAPI(title="RAG Éphémère")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration Base de données et LLM
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db_url = os.getenv("DATABASE_URL", "").replace("postgresql://", "postgresql+psycopg://")
llm = ChatGoogleGenerativeAI(model="models/gemini-flash-latest", temperature=0)

vector_store = PGVector(
    embeddings=embeddings,
    collection_name="ephemeral_docs",
    connection=db_url,
    use_jsonb=True,
)

class ChatRequest(BaseModel):
    question: str
    session_id: str

class ClearRequest(BaseModel):
    session_id: str

# 1. Route pour Uploader et Vectoriser le PDF
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...), session_id: str = Form(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés.")
    
    temp_path = f"temp_{session_id}.pdf"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()
        
        # Découpage du texte
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(docs)
        
        # On injecte la session dans les métadonnées
        for chunk in chunks:
            chunk.metadata["session_id"] = session_id
            
        # Envoi à la base de données par paquets
        for i in range(0, len(chunks), 15):
            batch = chunks[i:i+15]
            vector_store.add_documents(batch)
            
        print(f"--- SUCCESS: {len(chunks)} fragments ajoutés pour {session_id} ---")
        return {"status": "success", "message": f"{len(chunks)} fragments ingérés."}
    
    except Exception as e:
        print(f" Erreur Upload : {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

# 2. Route pour le Chat (filtré par session_id)
@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    try:
        retriever = vector_store.as_retriever(
            search_kwargs={
                "k": 5,
                "filter": {"session_id": request.session_id}
            }
        )
        
        template = """Tu es un assistant factuel. Réponds à la question en utilisant UNIQUEMENT le contexte fourni. 
Si tu ne sais pas ou si le contexte est vide, dis explicitement que tu ne sais pas.

CONTEXTE :
{context}

QUESTION : 
{question}

RÉPONSE :"""
        
        prompt = ChatPromptTemplate.from_template(template)
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        
        response = chain.invoke(request.question)
        return {"answer": response}
    except Exception as e:
        print(f"Erreur Chat : {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 3. Route pour NETTOYER la base de données sans SQL manuel
@app.post("/clear")
def clear_session(request: ClearRequest):
    try:
        session_id = request.session_id
        print(f"--- DEMANDE DE SUPPRESSION POUR LA SESSION : {session_id} ---")
        
        # On utilise directement l'URL brute de ta base de données (définie plus haut dans ton code)
        # On nettoie l'URL pour psycopg s'il y a un '+' (ex: postgresql+psycopg -> postgresql)
        connection_url = db_url.replace("postgresql+psycopg://", "postgresql://")
        
        # Connexion directe à PostgreSQL
        with psycopg.connect(connection_url) as conn:
            with conn.cursor() as cur:
                # Requête SQL directe pour cibler le JSONB 'cmetadata'
                cur.execute(
                    "DELETE FROM langchain_pg_embedding WHERE cmetadata->>'session_id' = %s",
                    (session_id,)
                )
                rows_deleted = cur.rowcount
                conn.commit()
                
        print(f"--- NETTOYAGE RÉUSSI : {rows_deleted} lignes supprimées dans PostgreSQL ---")
        return {"status": "success", "message": f"{rows_deleted} fragments supprimés."}
        
    except Exception as e:
        print(f" Erreur Nettoyage : {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)