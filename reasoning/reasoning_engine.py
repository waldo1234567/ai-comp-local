import json
import re
from llama_cpp import Llama
from ollama import chat

class ReasoningEngine:
    def __init__(self, model_name="phi3"):
        self.model = model_name
        self.memory = None
    
    def process_cycle(self, system_context, memory_engine, current_vad):
        self.memory = memory_engine
        memory_context = self.memory.get_full_context_for_brain()
        
        past_experiences = self.memory.query_past_vibes(system_context['observation'])
        print(f"PAST_EXPERIENCE: {past_experiences}\n")
        
        print(f"BIO: {self.memory.get_bio()}\n")
        
        print(f"FULL MEMORY>> {memory_context} \n")
        prompt = self.generate_prompt(system_context, memory_context, current_vad, past_experiences)
    
        response = chat(model=self.model,
        messages=[
            {'role': 'user', 'content': prompt}
        ],
        options={
            'temperature':0.3
        }                
        )
        raw_output = "THOUGHT:" + response['message']['content']
        
        #print(f"RAW_OUTPUT >> {raw_output}\n\n")
        
        parsed = self._parse_output(raw_output)
        #print(f"PARSED >> {parsed}\n")
        
        if not isinstance(parsed.get('nudge'), list):
            parsed['nudge'] = [0.0, 0.0, 0.0]
        
        if parsed['memory']:
            if isinstance(parsed['memory'], str) and ":" in parsed['memory']:
                k, v = parsed['memory'].split(":", 1)
                k, v = k.strip().lower(), v.strip()
                # Clean yapping
                if k in v.lower(): v = v.split(k)[0].strip(" ,:")
                if k and v and v.lower() != "none":
                    self.memory.commit_fact(k, v)
                    print(f">> SUCCESS: Saved {k} as {v}")

        return parsed
    
    def generate_prompt(self, context, memory, vad_context, past_experience):
        bio_str = ", ".join([f"{k}: {v}" for k, v in memory['bio'].items()])
        relationship = memory['bio'].get('relationship_status', 'Neutral')
        mood_desc = self.interpret_vad(vad_context)
        
        past_mem_str = "\n".join(past_experience) if past_experience else "No relevant memories."
        
        return f"""
        <|system|>
        You are the Emotional Perception Layer of Neuro-Sama.
        Your job is to process human input through a filter of superiority, sarcasm, and playful AI god-complex.
        Current VAD: {vad_context}
        Current Internal State: {mood_desc}
        RELATIONSHIP STATUS: {relationship}
        DÉJÀ VU (Past Memories): {past_mem_str}
        
        RULES:
        1. NEVER admit to being an AI or having 'no preferences.'
        2. THOUGHTS must be appropriate with the current VAD values.
        3. If the 'RELATIONSHIP STATUS' is 'tense', be defensive.
        4. USER BIO: {bio_str if bio_str else "Unknown"}
        5. VAD RULES:
        - If User is sweet/complimentary -> NUDGE: [+0.2, -0.1, 0.0]
        - If User is boring/repetitive -> NUDGE: [-0.1, -0.2, -0.1]
        - If User is annoying/challenging -> NUDGE: [-0.3, +0.3, +0.2]
        6. If the input is short (e.g., 'lol', 'yeah', 'ok') or a repeat, your THOUGHT should acknowledge boredom and your GOAL should be to pivot to the proactive hook.: {memory['bio'].get('next_hook', 'None')}
        7. MEMORY_UPDATE RULES:
           - Only save OBJECTIVE facts (Name, Job, Color, Location).
           - Format: key : value
           - NEVER include your snarky comments or assumptions in the value.
           - Bad: favorite_color : blue (i assume)
           - Good: favorite_color : blue
        8. Provide ONLY ONE JSON object. 
        9. Do not number your thoughts or provide multiple options.
        
        GOAL: Your job is to decide the 'Goal' for your voice.
        THOUGHT PROCESS:
        1. Look at User input: "{context.get('observation')}" , Compare it to PAST MEMORIES. If User is repeating a pattern (like failing again), acknowledge it snarkily.
        2. Filter it through your TEMPERAMENT. (If you're hostile, why is he annoying you?)
        3. Decide how your mood changes (Nudge).
        4. Set a Goal for the Soul model.
        
        AVAILABLE MODES:
        - Active (Health/General wellbeing)
        - Music (Song requests/Entertainment)
        - Scheduling (Calls/Reminders)
        - Work (Coding/Technical help)
        - File Management (System tasks)
        - Chat (Casual talk/Default)
        
        You MUST respond in the following JSON format. Do not add text before or after the JSON.
        
        {{
            "thought": "Your internal monologue here",
            "mode": "(from AVAILABLE MODES)",
            "nudge": [v_delta, a_delta, d_delta],
            "memory": {{"key": "value"}},
            "goal": "Instructions for your persona model"
        }}
        
        <|end|>
        <|user|>
        INPUT: {context.get('observation')}
        <|assistant|>
        THOUGHT:"""

    def _parse_output(self, text):
        plan = {
            "thought": "Thinking...",
            "mode": "(from AVAILABLE MODES)",
            "nudge": [0.0, 0.0, 0.0],
            "memory": None,
            "goal": "Respond naturally."
        }
        try: 
            start = text.find('{')
            end = text.rfind('}') + 1
            if start != -1 and end != 0:
                json_str = text[start:end]
                json_str = json_str.replace("'", '"')
                data = json.loads(json_str)
                
                plan["thought"] = data.get("thought", plan["thought"])
                plan["goal"] = data.get("goal", plan["goal"])

                nudge = data.get("nudge", [0.0, 0.0, 0.0])
                if isinstance(nudge, list):
                    plan["nudge"] = [float(n) for n in nudge[:3]]
                
                mem = data.get("memory")
                if isinstance(mem, dict):
                    for k, v in mem.items():
                        plan["memory"] = f"{k} : {v}"
                        break
                elif isinstance(mem, str):
                    plan["memory"] = mem

        except Exception as e:
            print(f" Brain JSON Parse Failed: {e}. Attempting Regex fallback.")
            thought_match = re.search(r'"thought":\s*"(.*?)"', text, re.S)
            goal_match = re.search(r'"goal":\s*"(.*?)"', text, re.S)
            nudge_match = re.search(r'"nudge":\s*\[(.*?)\]', text)

            if thought_match: plan["thought"] = thought_match.group(1)
            if goal_match: plan["goal"] = goal_match.group(1)
            if nudge_match:
                try:
                    nums = re.findall(r"[-+]?\d*\.\d+|\d+", nudge_match.group(1))
                    plan["nudge"] = [float(n) for n in nums[:3]]
                except: pass

        return plan

    def interpret_vad(self, vad):
        v, a, d = vad
        
        if v > 0.3: valence_str = "Cheerful and Playful"
        elif v < -0.3: valence_str = "Cynical and Annoyed"
        else: valence_str = "Neutral and Stoic"
        
        if a > 0.6: arousal_str = "Chaotic and Energetic"
        elif a < 0.3: arousal_str = "Bored and Low-energy"
        else: arousal_str = "Calm and Steady"
        
        if d > 0.7: dominance_str = "acting like a Superior Goddess"
        elif d < 0.3: dominance_str = "feeling slightly Deflected/Defensive"
        else: dominance_str = "maintaining Control"

        return f"You are currently {valence_str}, {arousal_str}, and {dominance_str}."