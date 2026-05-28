import psycopg
import os
from dotenv import load_dotenv

# 1. CHARGEMENT DES VARIABLES
load_dotenv()

def diagnostic_base_de_donnees():
    print("Démarrage du diagnostic de connexion...")
    
    # Récupération de l'URL de connexion définie dans le .env
    url = os.getenv("DATABASE_URL")
    
    if not url:
        print("Erreur : DATABASE_URL est introuvable dans le fichier .env")
        return

    try:
        # 2. TENTATIVE DE CONNEXION
        # On utilise psycopg, le connecteur standard pour PostgreSQL en Python
        with psycopg.connect(url) as conn:
            
            # Un curseur permet d'envoyer des commandes SQL à la base
            with conn.cursor() as cur:
                
                # 3. TEST DE VERSION
                cur.execute("SELECT version();")
                version = cur.fetchone()
                print(f"Connexion établie avec succès !")
                print(f"Détails : {version[0]}")

                # 4. VÉRIFICATION DE PGVECTOR
                # On regarde dans la liste des extensions si 'vector' est là
                cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';")
                extension = cur.fetchone()
                
                if extension:
                    print("L'extension 'pgvector' est déjà installée et active.")
                else:
                    print("'pgvector' n'est pas encore active. Tentative d'activation...")
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                    conn.commit()
                    print("'pgvector' a été activée avec succès !")

    except Exception as e:
        print(f"ÉCHEC DU DIAGNOSTIC :")
        print(f"Détail de l'erreur : {e}")
        print("\n--- Pistes de solution ---")
        print("1. Ton Docker est-il lancé ? (docker ps pour vérifier)")
        print("2. Le port est-il bien 5433 dans ton .env ?")
        print("3. Ton mot de passe dans le .env est-il le même que dans le docker-compose ?")

if __name__ == "__main__":
    diagnostic_base_de_donnees()