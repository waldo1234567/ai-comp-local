import os
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Semaphore
from fpdf import FPDF
from google import genai
from google.genai import types
import re
import hashlib

CATEGORIES = {
    #"movies": "D:/AI_Training/ext_knowledge/movies",
    "events": "D:/AI_Training/ext_knowledge/events"
}

from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("api_key")

ai_semaphore = Semaphore(2) 
client = genai.Client(api_key=API_KEY)

def load_blacklist(cat):
    path = f"{cat}_blacklist.json"
    if os.path.exists(path):
        with open(path, 'r') as f: return set(json.load(f))
    return set()

file_lock = threading.Lock()

def update_blacklist(cat, item):
    path = f"{cat}_blacklist.json"
    with file_lock:
        current = list(load_blacklist(cat))
        if item not in current:
            current.append(item)
            with open(path, 'w') as f:
                json.dump(current, f, indent=4)

def create_pdf(topic, content, category):
    """Standard PDF creation with the font fix we built."""
    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.add_font("ArialUni", fname=r"C:\Windows\Fonts\arial.ttf")
        pdf.add_font("ArialUni", style="B", fname=r"C:\Windows\Fonts\arialbd.ttf")
        
        pdf.set_font("ArialUni", style="B", size=16)
        pdf.cell(pdf.epw, 10, text=f"Knowledge Report: {topic}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)
        
        pdf.set_font("ArialUni", size=11)
        pdf.multi_cell(pdf.epw, 6, text=content)
        
        # sanitize filename for Windows (remove invalid chars, trim length)
        def make_safe_filename(s: str, maxlen: int = 150):
            # remove characters not allowed in Windows filenames and control chars
            name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', s)
            name = name.strip().rstrip('.')
            name = name.replace(' ', '_')
            name = name.lower()
            if len(name) > maxlen:
                h = hashlib.sha1(s.encode('utf-8')).hexdigest()[:8]
                name = name[:maxlen].rstrip('_') + '_' + h
            return name

        safe_name = make_safe_filename(topic)
        path = os.path.join(CATEGORIES[category], f"{safe_name}.pdf")
        os.makedirs(CATEGORIES[category], exist_ok=True)
        pdf.output(path)
        print(f"[SUCCESS] Saved {topic}")
    except Exception as e:
        print(f"[PDF ERROR] {topic}: {e}")
        
def research_topic(topic, category):
    """The threaded worker that talks to Gemini and saves the result."""
    with ai_semaphore:
        print(f"[*] Researching {topic}...")
        try:
            prompt = f"Write a 500-word encyclopedic entry for '{topic}' in the context of {category}. Use headers for Plot/History, Impact, and Legacy."
            response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
            
            content = response.text
            create_pdf(topic, content, category)
            update_blacklist(category, topic)
            
            # Small cooldown to respect RPM limits
            time.sleep(5) 
        except Exception as e:
            print(f"[AI ERROR] {topic}: {e}")

async def run_research_loop():
    while True: # Let it run until you stop it
        for cat in CATEGORIES.keys():
            blacklist = load_blacklist(cat)
            
            if cat == "events":
                persona = (
                    "Search for the most controversial viral internet events, sensations,"
                    "and influencer drama from late 2019 to early 2025"
                    "Look for specific names like 'Logan Paul', 'MrBeast', 'Kai Cenat', or political figures. "
                    "Ignore general trends. Focus on specific breaking news headlines."
                    "DO NOT invent future events or sci-fi scenarios."
                    "Focus on events that relate to gen Z and gen Alpha culture."
                    )
                picker_prompt =(
                    f"{persona}\n"
                    f"List 5 specific {cat} that are NOT in this list: {list(blacklist)[-30:]}. "
                    "Return ONLY a JSON list of strings."
                )
                
                # First, run a search-enabled generation to gather search results.
                try:
                    search_resp = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=picker_prompt,
                        config=types.GenerateContentConfig(
                            tools=[types.Tool(google_search=types.GoogleSearch())],
                            temperature=0.2,
                        )
                    )
                    
                    print(f"[DEBUG] Search response for {cat}: {repr(search_resp)[:1000]}")
                except Exception as e:
                    print(f"[WARN] Search-enabled generation failed: {e}")
                    search_resp = None

                # Extract text from the search response (limit size) and
                # run a second generation WITHOUT tools to produce strict JSON.
                search_text = None
                if search_resp is not None:
                    search_text = getattr(search_resp, "text", None)
                if not search_text:
                    search_text = repr(search_resp)[:2000]
                # Try to extract a JSON array directly from the search output
                def extract_json_list(text: str):
                    if not text:
                        return None
                    # Look for ```json code fences first
                    m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.S)
                    if m:
                        try:
                            return json.loads(m.group(1))
                        except Exception:
                            pass
                    # Fallback: take the first '[' and the last ']' and try to parse
                    start = text.find('[')
                    end = text.rfind(']')
                    if start != -1 and end != -1 and end > start:
                        candidate = text[start:end+1]
                        try:
                            return json.loads(candidate)
                        except Exception:
                            pass
                    return None

                parsed = extract_json_list(search_text)
                print(f"[DEBUG] Extracted JSON list for {cat}: {repr(parsed)[:1000]}")
                if parsed is not None:
                    # Use the parsed list directly and launch workers immediately
                    new_topics = parsed
                    print(f"[DEBUG] Using parsed topics for {cat} (skipping conversion call)")
                    with ThreadPoolExecutor(max_workers=3) as executor:
                        for topic in new_topics:
                            executor.submit(research_topic, topic, cat)
                    # continue to next category (skip the later resp parsing)
                    continue
                else:
                    # If no JSON found, ask the model (without tools) to convert
                    process_prompt = (
                        f"Only extract items that appear verbatim in the 'Search results' below.\n"
                        f"Using the following search results, list up to 5 specific {cat} that are NOT in this list: {list(blacklist)[-30:]}\n"
                        "Search results:\n" + search_text + "\n"
                        "Return ONLY a JSON list of strings. Do not invent or add items not present in the search results."
                    )

                    resp = client.models.generate_content(
                        model="gemini-2.0-flash",
                        contents=process_prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.2,
                        )
                    )
                
                print(f"[DEBUG] Processed response for {cat}: {repr(resp)[:1000]}")
            else: # movies
                persona = ("Focus on movies released in 2024, 2025, and upcoming 2026. "
                           "Include streaming hits, AI-themed sci-fi, and viral horror.")
                
                picker_prompt =(
                    f"{persona}\n"
                    f"List 5 specific {cat} that are NOT in this list: {list(blacklist)[-30:]}. "
                    "Return ONLY a JSON list of strings."
                )
            
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=picker_prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.8
                    )
                )
                
            # Parse response text defensively — sometimes the model returns
            # empty or non-JSON output (tools, errors, or different mime types).
            try:
                text = getattr(resp, "text", None)
                if not text:
                    print(f"[WARN] Empty response text for category {cat}. Resp: {repr(resp)[:500]}")
                    continue
                new_topics = json.loads(text) # type: ignore
            except json.JSONDecodeError as e:
                print(f"[WARN] JSON parse failed for category {cat}: {e}. Resp repr: {repr(resp)[:1000]}")
                continue

            # Launch threads for the 5 topics
            with ThreadPoolExecutor(max_workers=3) as executor:
                for topic in new_topics:
                    executor.submit(research_topic, topic, cat)
            
        
        print("\n[!] Batch complete. Sleeping 1 minute before next cycle...")
        time.sleep(60)
        
if __name__ == "__main__":
    import asyncio
    asyncio.run(run_research_loop())