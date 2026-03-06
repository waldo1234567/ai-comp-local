import os
os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "D:/ms-playwright"
import asyncio
from google import genai
from google.genai import types
import json
import re
from playwright.async_api import async_playwright
from fpdf import FPDF
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("api_key")
BLACKLIST_FILE = "blacklist.json"
OUTPUT_DIR = "D:/AI_Training/ext_knowledge"



client = genai.Client(api_key=API_KEY)
def load_blacklist():
    if not os.path.exists(BLACKLIST_FILE):
        return set()
    try:
        with open(BLACKLIST_FILE, 'r') as f:
            data = json.load(f)
            return set(data) if isinstance(data, list) else set()
    except (json.JSONDecodeError, ValueError):
        print("[!] Blacklist corrupted. Starting fresh.")
        return set()

blacklist = load_blacklist()

async def get_slang_list(count=10):
    """Gemini scouts for the most recent brainrot/slang terms."""
    blocked_str = ", ".join(list(blacklist)[-30:])
    prompt = f"List {count} trending Gen Alpha or Gen Z slang terms from 2025-2026. Avoid: {blocked_str}. Return ONLY a JSON list of strings."
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json")
    )
    return json.loads(response.text) # type: ignore

def save_as_pdf(word, data_list):
    """Saves Urban Dictionary results into a clean, structured PDF."""
    pdf = FPDF()
    pdf.add_page()
    
    font_dir = r"C:\Windows\Fonts"
    pdf.add_font("ArialUni", fname=os.path.join(font_dir, "arial.ttf"))          # Regular
    pdf.add_font("ArialUni", style="B", fname=os.path.join(font_dir, "arialbd.ttf")) # Bold
    pdf.add_font("ArialUni", style="I", fname=os.path.join(font_dir, "ariali.ttf"))  # Italic

    effective_width = pdf.epw 

    pdf.set_font("ArialUni", size=16)
    pdf.cell(effective_width, 10, text=f"Term: {word}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    for i, entry in enumerate(data_list):
        meaning = entry.get('meaning', 'N/A')
        example = entry.get('example', 'N/A')
        
        # Ensure we are at the left margin before starting a multi_cell
        pdf.set_x(pdf.l_margin)
        
        pdf.set_font("ArialUni", style="B", size=11)
        pdf.multi_cell(effective_width, 6, text=f"Definition {i+1}:", new_x="LMARGIN", new_y="NEXT")
        
        pdf.set_font("ArialUni", size=10)
        pdf.multi_cell(effective_width, 5, text=meaning, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        
        pdf.set_font("ArialUni", style="I", size=9)
        pdf.multi_cell(effective_width, 5, text=f"Usage: {example}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(8)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filename = f"{word.replace(' ', '_').lower()}.pdf"
    pdf.output(os.path.join(OUTPUT_DIR, filename))

async def main_worker():
    global blacklist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    terms = await get_slang_list(10)
    
    for term in terms:
        if term.lower() in blacklist: continue
        
        print(f"[*] Fetching: {term}")
        api_url = f"https://unofficialurbandictionaryapi.com/api/search?term={term}&limit=3"
        
        try:
            res = requests.get(api_url).json()
            if res.get('found') and res.get('data'):
                save_as_pdf(term, res['data'])
                print(f"[+] Saved PDF for {term}")
                blacklist.add(term.lower())
            else:
                print(f"[-] Term not found: {term}")
        except Exception as e:
            print(f"[!] Error fetching {term}: {e}")
            
        await asyncio.sleep(1) # Be nice to the API

    # Save Blacklist
    with open(BLACKLIST_FILE, 'w') as f:
        json.dump(list(blacklist), f, indent=4)

asyncio.run(main_worker())
