import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load API key from .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

genai.configure(api_key=api_key)

# Initialize Gemini models once
text_model = genai.GenerativeModel("gemini-1.5-flash")
image_model = genai.GenerativeModel("gemini-1.5-flash-latest")

# ----------------------------
# Text-only response
# ----------------------------
def text_chat(prompt: str = "Hello Gemini! Can you introduce yourself?") -> str:
    """Generate text response from Gemini"""
    response = text_model.generate_content(prompt)
    print("Text Chat Response:", response.text)
    return response.text

# ----------------------------
# Image understanding response
# ----------------------------
def image_chat(image_filename: str) -> str:
    """
    Describe an image using Gemini.
    image_filename: relative path inside data/train/images or data/val/images
    """
    image_path = os.path.join("data/train/images", image_filename)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    img_file = genai.upload_file(image_path)
    response = image_model.generate_content(
        ["Describe this image in detail.", img_file]
    )
    print("Image Chat Response:", response.text)
    return response.text

# ----------------------------
# Test the functions
# ----------------------------
if __name__ == "__main__":
    # Text generation test
    text_chat()

    # Image understanding test
    image_chat("tower.jpg")
