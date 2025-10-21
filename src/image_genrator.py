import os
from dotenv import load_dotenv
from google import genai
from google.genai.types import GenerateContentConfig, Modality
from PIL import Image
from io import BytesIO

# ----------------------------
# Setup environment and API
# ----------------------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Output folder
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize client
client = genai.Client(api_key=API_KEY)

# ----------------------------
# Generate Image Function
# ----------------------------
def generate_image(prompt: str, output_name: str = "generated_image") -> str:
    """
    Generate an image using Gemini AI.
    
    Args:
        prompt (str): Text prompt for image generation.
        output_name (str): Name of saved file (without extension).
    
    Returns:
        str: Path of saved image.
    """
    try:
        config = GenerateContentConfig(
            response_modalities=[Modality.IMAGE],
            candidate_count=1
        )

        response = client.models.generate_content(
            model="gemini-2.5-flash-image-preview",
            contents=prompt,
            config=config
        )

        if not response.candidates:
            raise ValueError("No candidates returned. Try another prompt.")

        parts = response.candidates[0].content.parts
        saved_files = []

        for idx, part in enumerate(parts):
            if hasattr(part, "inline_data") and part.inline_data:
                img = Image.open(BytesIO(part.inline_data.data))
                filename = os.path.join(OUTPUT_DIR, f"{output_name}_{idx}.png")
                img.save(filename)
                saved_files.append(filename)
                print(f"Image saved as: {filename}")
            elif hasattr(part, "text") and part.text:
                print("Model Text Output:", part.text)

        return saved_files

    except Exception as e:
        print(f"Error during generation: {e}")
        return []

# ----------------------------
# Test the function
# ----------------------------
if __name__ == "__main__":
    prompt = input("Enter image prompt: ")
    generate_image(prompt)
