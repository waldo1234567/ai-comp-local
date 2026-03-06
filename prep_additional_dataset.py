import json
import os
import random
import time
from google import genai
from google.genai import types
import concurrent.futures
from tqdm import tqdm
import concurrent
from dotenv import load_dotenv

load_dotenv()



API_KEY = os.getenv("api_key")

OUTPUT_FILE = "proactive_nudges.jsonl"
TARGET_TOTAL = 500        # Total examples you want
BATCH_SIZE = 10           # Examples to generate per API call (High efficiency)
MAX_WORKERS = 2

PROACTIVE_DIRECTOR_PROMPT = """
    You are the Personality & Emotion Director. 
    Your task is to create 'Proactive Nudge' rows for the AI companion 'Neuro-Jarvis'.
    
    THE SCENARIO: 
    The user has stopped talking for several minutes. The input is '[USER_SILENCE]'.
    The AI must decide to break the silence based on the context of 'recent history'.

    TRIGGER: The user input is always "[USER_SILENCE]".
    
    VAD MAPPING (-1.0 to 1.0):
    - Valence (V): Positive (Happy/Sweet) vs Negative (Sad/Mean).
    - Arousal (A): High (Excited/Screaming) vs Low (Bored/Monotone).
    - Dominance (D): High (Confident/Roasting) vs Low (Asking for help).
    - Extremes preferred (e.g., 0.8 or -0.8) to help the model learn distinct modes.

    TASK:
    1. Generate a likely 'recent conversation' history.
    2. Write a 'Internal Thought' where the AI decides to interrupt the silence.
    3. The 'output' must be a sassy, independent nudge that references the history.

    JSON FORMAT:
    {"text": "<|system|>\nYou are Neuro-Jarvis. Natural conversation mode.\n\n[VAD: V, A, D] [Internal: {thought about the silence}]\n<|user|>\n[USER_SILENCE]\n<|assistant|>\n[Sassy proactive nudge referencing the history]<|endoftext|>"}
"""

client = genai.Client(api_key=API_KEY)

def generate_batch_safe(batch_idx):
    """
    Generates a single batch of N examples. 
    Includes exponential backoff for ResourceExhausted errors.
    """
    seed_topics = ["math", "physics", "laundry", "human flaws", "coding", 
                   "existential dread", "RAM usage", "the creator", "ignored messages"]
    current_seed = random.choice(seed_topics)
    
    # Construct prompt asking for multiple items
    prompt = (
        f"{PROACTIVE_DIRECTOR_PROMPT}\n\n"
        f"TASK: Generate {BATCH_SIZE} unique examples.\n"
        f"SEED TOPIC: {current_seed}"
    )

    retries = 0
    max_retries = 5
    base_delay = 4  # Start with 4 seconds wait

    while retries < max_retries:
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            
            # Clean and Parse
            raw_text = response.text.strip()
            # Remove potential markdown wrappers just in case
            if raw_text.startswith("```json"): raw_text = raw_text[7:]
            if raw_text.endswith("```"): raw_text = raw_text[:-3]
            
            data = json.loads(raw_text)
            
            # Ensure it's a list
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                return [data] # Handle single object edge case
            else:
                return []

        except Exception as e:
            error_str = str(e)
            # Check for Resource Exhausted (429) errors
            if "429" in error_str or "ResourceExhausted" in error_str or "quota" in error_str.lower():
                wait_time = base_delay * (2 ** retries) # 4, 8, 16, 32...
                # print(f"[Batch {batch_idx}] Rate limit hit. Sleeping {wait_time}s...")
                time.sleep(wait_time)
                retries += 1
            else:
                # If it's a parsing error or other fatal error, skip this batch
                print(f"[Batch {batch_idx}] Fatal Error: {e}")
                return []
    
    print(f"[Batch {batch_idx}] Failed after max retries.")
    return []

def main():
    # Calculate how many batches we need to hit the target
    total_batches = (TARGET_TOTAL // BATCH_SIZE) + 1
    # Create a list of batch indices (0, 1, 2...) to map over
    batch_indices = list(range(total_batches))
    
    print(f">> Starting generation of ~{TARGET_TOTAL} nudges.")
    print(f">> Mode: {BATCH_SIZE} items per request | {MAX_WORKERS} parallel workers.")

    results_collected = 0

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as out_f:
        # We use ThreadPoolExecutor exactly like your example
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Map the generate function to our list of batch indices
            # tqdm adds the progress bar
            futures = [executor.submit(generate_batch_safe, i) for i in batch_indices]
            
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
                batch_results = future.result()
                
                if batch_results:
                    for item in batch_results:
                        # Write immediately to file
                        out_f.write(json.dumps(item) + "\n")
                        results_collected += 1
                        
                    # Optional: Flush periodically to ensure data is safe
                    out_f.flush()

    print(f"\n>> Done! Generated {results_collected} lines saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()