import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

try:
    print("--- LISTE DES MODÈLES DISPONIBLES POUR TA CLÉ ---")
    for m in genai.list_models():
        # On affiche le nom de chaque modèle que Google t'autorise à utiliser
        print(f"{m.name}")
    
    print("\nSi une liste s'est affichée, ta clé est PARFAITE.")
    print("Regarde si tu vois 'models/text-embedding-004' ou 'models/embedding-001' dans la liste.")

except Exception as e:
    print(f"ERREUR API : {e}")