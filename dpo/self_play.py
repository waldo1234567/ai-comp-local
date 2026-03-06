import os
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import json
from datetime import datetime
from llama_cpp import Llama
from google import genai
from google.genai import types

class GeminiUser:
    def __init__(self, api_key):
        self.client = genai.Client(api_key=api_key)
        self.turn_count = 0
        self.current_vad = {"V": 0.5, "A": 0.5, "D": 0.5}

    def generate_prompt(self, neuro_response=None,force_new=False):
        if force_new or self.turn_count > 6 or not neuro_response:
            self.turn_count = 0
        
        if force_new:
            self.turn_count = 0
            system_prompt =f"""You are a {random.choice(['curious', 'skeptical', 'excited', 'bored'])} user talking to Neuro, not Neuro the streamer, but a living ai companion that live inside the laptop.
            Generate an opening message. Be creative: ask questions, make statements, challenge, or be weird.
            Also pick the emotional state V-A-D for neuro:
            - [V]: -0.8 (Sardonic) to 0.6 (Rarely soft, usually condescending)
            - [A]: 0.9 (Chaotic/interrupting) to 0.2 (Slow, calculating, creepy calm)
            - [D]: 0.8 (Superiority complex) to -0.4 (Needy, wants input)
            - Extremes preferred (e.g., 0.8 or -0.8) to help the model learn distinct modes.

            Reply in JSON:
            {{"user_message: "your message",  "neuro_vad": {{"V": 0.2, "A": 0.7, "D": 0.8}}}}"""
        
        else:
            self.turn_count += 1
            system_prompt = f"""Neuro just said: "{neuro_response}". 
            Respond naturally. Continue the topic OR say [SWITCH] if boring.
            Respond and pick Neuro's NEW VAD based on conversation flow.
            Pick Neuro's NEW V-A-D based on her response:
            - V: -0.8 (sardonic) to 0.6 (soft/condescending)
            - A: 0.9 (chaotic) to 0.2 (creepy calm)
            - D: 0.8 (superior) to -0.4 (needy)
            FOLLOW this JSON format:
            {{"user_message": "your response or [SWITCH]", "neuro_vad": {{"V": 0.3, "A": 0.6, "D": 0.7}}}}"""
        
        try:
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=system_prompt,
                config={"response_mime_type": "application/json"}
            )
            
            result = json.loads(response.text.strip()) # type: ignore
            vad = result.get("neuro_vad", {})
            
            v = float(vad.get("V", 0.0))
            v = max(-0.8, min(0.6, v))
            
            # A: 0.2 to 0.9
            a = float(vad.get("A", 0.5))
            a = max(0.2, min(0.9, a))
            
            # D: -0.4 to 0.8
            d = float(vad.get("D", 0.2))
            d = max(-0.4, min(0.8, d))
            
            result["neuro_vad"] = {
                "V": round(v, 2),
                "A": round(a, 2), 
                "D": round(d, 2)
            }
            
            if result["user_message"] == "[SWITCH]":
                return self.generate_prompt(force_new=True)
            if "vad" in result: 
                self.current_vad = result["vad"]
            return result
        
        except Exception as e:
            print(f"Error: {e}")
            return {"user_message": "Hello", "neuro_vad": {
                    "V": random.choice([-0.8, -0.6, 0.4, 0.6]),  # Extremes preferred
                    "A": random.choice([0.2, 0.3, 0.8, 0.9]),
                    "D": random.choice([-0.4, -0.2, 0.6, 0.8])
                }}

        

class SelfPlay:
    def __init__(self, gemini_key, model_path):
        self.gemini = GeminiUser(gemini_key)
        self.model = Llama(
            model_path=model_path,
            n_gpu_layers=20,
            n_ctx=2048,
            verbose=False
        )
        self.log_file = "conversations.jsonl"
        self.conv_id = 0
        self.neuro_vad = {
            "V": random.choice([-0.8, -0.6, 0.4, 0.6]),
            "A": random.choice([0.2, 0.3, 0.8, 0.9]),
            "D": random.choice([-0.4, -0.2, 0.6, 0.8])
        }
        
    def run(self, target = 600):
        for i in range(target):
            print(f"\nConversation {i+1}/{target}")
            self.conv_id += 1
            history = []
            
            user_input = self.gemini.generate_prompt(force_new=True)
            user_msg = user_input["user_message"]
            self.neuro_vad = user_input["neuro_vad"]
            
            print(f"User: {user_msg[:60]}...")
            print(f"Neuro VAD: {self.neuro_vad}")
            
            for turn in range(8):
                prompt = self._build_prompt(user_input, history)
                
                if len(self.model.tokenize(prompt.encode())) > 2048 - 200:
                    break
                
                output = self.model.create_completion(
                    prompt=prompt,
                    max_tokens=180,
                    temperature=0.9,
                    stop=["<|user|>", "<|system|>", "\n\n"]
                )

                response = output["choices"][0]["text"].strip() # type: ignore
                response = response.replace("<|user|>", "").replace("<|assistant|>", "")
                
                print(f"Neuro (V={self.neuro_vad['V']}): {response[:60]}...")
                
                self._log(user_msg, self.neuro_vad, response, history, turn)
                
                history.append({
                    "user": user_msg,
                    "assistant": response,
                    "neuro_vad": self.neuro_vad
                })
                
                user_input = self.gemini.generate_prompt(response)
                user_msg = user_input["user_message"]
                self.neuro_vad = user_input["neuro_vad"]
                if user_msg == "[SWITCH]":
                    break
                
            if (i + 1) % 10 == 0:
                print(f">>> Progress: {i+1}/{target}")
                
    def _build_prompt(self, user_msg, history):
        parts = [f"<|system|>You are Neuro. State: V={self.neuro_vad['V']}, A={self.neuro_vad['A']}, D={self.neuro_vad['D']}"]
        for h in history[-2:]:
            parts.extend([f"<|user|>{h['user']}", f"<|assistant|>{h['assistant']}"])
        parts.extend([f"<|user|>{user_msg}", "<|assistant|>"])
        prompt = "\n".join(parts)
        return prompt
    
    def _log(self, user_msg, neuro_vad ,response, history, turn):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "conversation_id": self.conv_id,
            "turn": turn,
            "user": user_msg,
            "neuro_vad": neuro_vad,
            "assistant": response,
            "history": history[-2:] if len(history) >= 2 else []
        }
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
            
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    bot = SelfPlay(gemini_key=os.getenv("api_key"), model_path="D:/AI_Training/neuro_v2-q4_k_m.gguf")
    bot.run()