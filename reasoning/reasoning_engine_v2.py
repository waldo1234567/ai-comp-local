import json
import re
from ollama import chat

class ReasoningEngine:
    def __init__(self, model_name = "phi3:3.8b"):
        self.model = model_name
        
    def interpret_pulse(self, pulse_data):
        prompt = f"""
        Analyze these system stats and summarize the human's current state in one sentence.
        Stats: {json.dumps(pulse_data)}
        Rule: If everything is normal, return 'Normal'. Otherwise, describe the anomaly (e.g., 'User is coding late', 'GPU is overheating').
        """
        
        try:
            response = chat(model=self.model, messages=[{'role': 'user', 'content': prompt}])
            return response['message']['content'].strip()
        except Exception as e:
            return f"System Pulse Error: {e}"
        
    def select_tool(self, task, tool_menu):
        prompt = f"""
        You are a function calling engine.
        TASK: {task}
        AVAILABLE TOOLS:
        {tool_menu}
        
        RULES:
        1. Return ONLY valid JSON.
        2. Pick exactly ONE tool.
        3. Do not include comments or 'if/then' logic in the parameters.
        Format:
        {{
            "action": "tool_name",
            "parameters": {{"param_name": "value"}}
        }}
        """
        
        try:
            response =  chat(model=self.model, messages=[{'role': 'user', 'content': prompt}])
            text = response['message']['content'].strip()
            
            print(f"TEXT FROM SELECT TOOLS:>> \n {text}")
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
            return {"action": "none", "error": "No JSON found"}
            
        except Exception as e:
            return {"action": "none", "error": str(e)}
        
    def detect_intent(self, user_input):
        prompt = f"""
        Instruct: Classify the User input as 'CHAT' (casual talk) or 'TASK' (needs a tool/action).
    
        Example 1: "Hello!" -> CHAT
        Example 2: "Search for pizza" -> TASK
        Example 3: "How are you?" -> CHAT
        Example 4: "List my files" -> TASK
        Example 5: "Help me search github website -> TASK
        
        Input: "{user_input}"
        """
        response = chat(model=self.model, messages=[{'role': 'user', 'content': prompt}], options={
            'temperature':0.1,
            'stop': ["\n"]
        })
        return response['message']['content'].strip().upper()
        
        