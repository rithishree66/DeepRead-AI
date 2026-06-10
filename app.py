# app.py
import os
import sys
from io import BytesIO
from flask import Flask, render_template, request, jsonify
from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv

# --- Flask App Configuration ---
app = Flask(__name__)

# --- API Key Configuration ---
load_dotenv() # Load variables from the .env file

try:
    # Fetch the API Key from the environment variable (DEEPREADAI_API_KEY)
    API_KEY = os.environ.get('DEEPREADAI_API_KEY')
    if not API_KEY:
        raise ValueError("DEEPREADAI_API_KEY environment variable not set. Check your .env file.")
        
    genai.configure(api_key=API_KEY)
    print("Gemini API configured successfully.")
except Exception as e:
    print(f"FATAL ERROR: API Key configuration failed. Details: {e}")
    sys.exit(1)

# --- Multimodal AI Processing Function ---
PREFERRED_MODELS = [
    'models/gemini-1.5-flash-latest',
    'models/gemini-pro-vision'
]

def generate_enriched_notes(image_data):
    """Processes raw image bytes using a multimodal AI (Gemini)."""
    try:
        img = Image.open(BytesIO(image_data))

        # --- DYNAMIC MODEL SELECTION ---
        model_name = None
        model_list = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
        
        for m in PREFERRED_MODELS:
            if m in model_list:
                model_name = m
                break
        
        if not model_name:
            vision_fallbacks = [m for m in model_list if 'vision' in m or 'flash' in m]
            if vision_fallbacks:
                model_name = vision_fallbacks[0]
            else:
                return "Error: Could not find a suitable vision-capable AI model.", 500

        model = genai.GenerativeModel(model_name)

        # The Comprehensive Prompt
        prompt = """
        You are an expert educator and study assistant. Your task is to analyze the provided image of handwritten notes and generate enriched content from it.

        Follow these steps precisely:
        1.  **Transcribe & Correct:** Carefully read all the handwritten text in the image and transcribe it accurately, correcting any spelling or grammar mistakes.
        2.  **Enrich the Content:** Based on the corrected text, generate a detailed study guide. This guide should include:
                * A "Key Concepts" section summarizing the main points.
                * An "In-Depth Explanation" section elaborating on each concept.
                * A "Further Reading & Related Topics" section with suggestions for deeper learning.

        Please format the final output using clear Markdown. Start with the enriched content directly.
        """
        
        # Call the Gemini API
        response = model.generate_content([prompt, img])
        return response.text, 200

    except Exception as e:
        if "429" in str(e):
            return "API Quota Exceeded. Please check your billing settings.", 429
        return f"An unexpected error occurred during AI processing: {e}", 500

# --- Flask Routes ---

@app.route('/', methods=['GET'])
def index():
    """Renders the main upload page."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handles file upload and calls the AI function."""
    if 'file' not in request.files or request.files['file'].filename == '':
        return jsonify({'success': False, 'error': 'No file uploaded or selected'}), 400
    
    file = request.files['file']
    
    if file:
        # Read the file content directly into memory as bytes
        image_data = file.read()
        
        # Process the image data using the AI function
        enriched_text, status_code = generate_enriched_notes(image_data)
        
        if status_code == 200:
            return jsonify({'success': True, 'result': enriched_text}), 200
        else:
            return jsonify({'success': False, 'error': enriched_text}), status_code

if __name__ == '__main__':
    # Use 127.0.0.1 (localhost) for local development
    app.run(debug=True, host='127.0.0.1', port=5000)