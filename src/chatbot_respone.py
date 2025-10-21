import os
import pickle
import numpy as np
import faiss
from dotenv import load_dotenv
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# -------------------------------
# 1️ Load API key for Gemini
# -------------------------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")
genai.configure(api_key=API_KEY)
gemini_model = genai.GenerativeModel("gemini-1.5-flash")

# -------------------------------
# 2️ Load FAISS index
# -------------------------------
faiss_index_path = "faiss_index/multimodal.index"
if not os.path.exists(faiss_index_path):
    raise FileNotFoundError("FAISS index not found. Run faiss_indexing.ipynb first.")
faiss_index = faiss.read_index(faiss_index_path)

# -------------------------------
# 3️ Load classifier
# -------------------------------
classifier_path = "models/classifier_384.pkl"
if not os.path.exists(classifier_path):
    raise FileNotFoundError("Classifier not found. Train it on 384-dim embeddings first.")
with open(classifier_path, "rb") as f:
    classifier = pickle.load(f)

# -------------------------------
# 4️ Load SentenceTransformer for embeddings
# -------------------------------
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# -------------------------------
# 5️ Hybrid response function
# -------------------------------
def get_response(user_input, top_k=3):
    # 5.1 Generate query embedding
    query_emb = embedding_model.encode([user_input]).astype("float32")
    
    # 5.2 FAISS similarity search
    try:
        distances, indices = faiss_index.search(query_emb, top_k)
        faiss_results = indices[0].tolist()
    except Exception as e:
        print("FAISS search failed:", e)
        faiss_results = []

    # 5.3 Classifier prediction
    try:
        pred = classifier.predict(query_emb)
        classifier_result = pred[0]
    except Exception as e:
        print("Classifier prediction failed:", e)
        classifier_result = None

    # 5.4 Gemini response
    try:
        response = gemini_model.generate_content(user_input)
        gemini_text = response.text
    except Exception as e:
        print("Gemini API failed:", e)
        gemini_text = ""

    # 5.5 Combine results
    final_response = ""
    if classifier_result:
        final_response += f"The system predicts: {classifier_result}. "
    if faiss_results:
        final_response += f"Similar items in knowledge base: {faiss_results}. "
    if gemini_text:
        final_response += f"Gemini says: {gemini_text}"

    return final_response.strip() or "Sorry, I don't understand."

# -------------------------------
# 6️ Interactive chat
# -------------------------------
if __name__ == "__main__":
    print("Multimodal Chatbot (Hybrid Mode)")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        reply = get_response(user_input)
        print("Bot:", reply)
