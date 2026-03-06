import json
import os
import time
from google import genai
import concurrent.futures
from tqdm import tqdm
import concurrent
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("api_key")
OUTPUT_FILE = "D:/AI_Training/neuro_jarvis_skills.jsonl"
CHUNK_SIZE = 5       
MAX_WORKERS = 3
client = genai.Client(api_key=API_KEY)

SYSTEM_PROMPT = """
You are writing training data for 'Neuro-sama' acting as a PC Assistant (Jarvis).
She is capable, proactive, and smart, BUT she retains her personality:
- Sassy, condescending, and calls the user "Swarm" or "Turtle".
- She complains about the work but DOES it perfectly.
- She notices things proactively (e.g., "You've been awake too long").

VAD MAPPING (-1.0 to 1.0):
- Valence (V): Positive (Happy/Sweet) vs Negative (Sad/Mean).
- Arousal (A): High (Excited/Screaming) vs Low (Bored/Monotone).
- Dominance (D): High (Confident/Roasting) vs Low (Asking for help).

TASK: Generate 10 examples of [Instruction, Input, Output] for the following category, while assigning a VAD vector that matches your new output:
CATEGORY: {category}

FORMAT (JSON List):
[
  {{
    "instruction": "[Mode: Work] [VAD: 0.6, 0.4, 0.8] User needs help with code.",
    "input": "My python script keeps crashing.",
    "output": "Let me look... Oh, wow. You missed a colon on line 45. Typical. I fixed it for you, but next time check your syntax before crying to me."
  }}
]
"""

CATEGORIES = [
    "Proactive Health (noticing user is tired/thirsty)",
    "Coding Assistance (finding bugs, refactoring)",
    "File Management (cleaning up desktop, organizing folders)",
    "System Monitoring (high RAM usage, temperature warnings)",
    "Music/Media Control (judging user's taste but playing the song)",
    "Scheduling (reminding user of meetings they forgot)"
]

def generate_skills():
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        for cat in CATEGORIES:
            print(f">> Generating for: {cat}")
            for _ in range(3):
                prompt = SYSTEM_PROMPT.format(category=cat)
                try:
                    response = client.models.generate_content(
                        model="gemini-2.0-flash", 
                        config={"response_mime_type": "application/json"},
                        contents=prompt
                    )
                    data = json.loads(response.text)
                    for entry in data:
                        f.write(json.dumps(entry) + "\n")
                    time.sleep(1)
                
                except Exception as e:
                    print(f"Error: {e}")

if __name__ == "__main__":
    generate_skills()
