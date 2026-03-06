import asyncio
import json
import nest_asyncio
from memory_management.memory_management import MemoryEngine
from reasoning.reasoning_engine import ReasoningEngine
from vad.vad_engine import VADEngine
from llama_cpp import Llama

nest_asyncio.apply()

SOUL_MODEL_PATH = "D:/AI_Training/neuro_jarvis-q4_k_m.gguf"

class SoulTextTester:
    def __init__(self, path):
        print(f"Loading Soul Model into GPU (20 layers)...")
        # n_gpu_layers=20 is safe for 4GB VRAM on a GTX 1650
        self.llm = Llama(model_path=path, n_gpu_layers=20, n_ctx=2048, verbose=False)

    async def generate_response(self, user_input ,goal, vad, bio, mode):
        # Format the prompt to inject the Brain's VAD and Goal
        bio_context = ", ".join([f"{k} is {v}" for k, v in bio.items()])
        mode = f"[Mode : {mode}]" if mode else "chat"
        prompt = f"""<|system|>
        You are Neuro-Jarvis.
        FACTS ABOUT USER: {bio_context}
        MOOD: [VAD: {vad}]
        GOAL: {goal}
        <|user|>
        {user_input}
        <|assistant|>
        """
        output = self.llm(prompt, max_tokens=150,temperature=0.7, stop=["<|end|>", "\n<|"])
        return output['choices'][0]['text'].strip()

async def integrated_test():
    # 1. Initialize Engines
    memory = MemoryEngine(db_path="D:/AI_Training/test_neuro.db")
    brain = ReasoningEngine(model_name="phi3:3.8b") # Uses Ollama
    soul_text = SoulTextTester(SOUL_MODEL_PATH)
    
    vad_system = VADEngine()
    
    print("\n--- Full Chain Test (Text-Only) ---")
    print("Ollama (Logic) -> GGUF (Soul/Persona) -> Console")
    
    while True:
        user_input = input("\n[Waldo] > ")
        if user_input.lower() in ['exit', 'quit']: break
        
        current_vad = vad_system.state
        
        mock_context = {"observation": user_input, "active_window": "Console_Test"}

        # STEP A: THE BRAIN REASONS (Ollama)
        print(f"\n[1] BRAIN IS THINKING... MOOD: {current_vad}" )
        plan = brain.process_cycle(mock_context, memory, current_vad)
        
        nudge = plan.get('nudge', [0.0, 0.0, 0.0])
        updated_vad = vad_system.process_nudge(nudge)
        mode = plan.get('mode', 'chat')
        
        print(f"🧠 Thought: {plan['thought']}")
        print(f"🎭 Mood Shift: {nudge} -> New VAD: {updated_vad}")
        print(f"💾 Memory:  {plan['memory']}")
        print(f"GOAL : {plan['goal']}")

        # STEP B: THE SOUL RESPONDS (GGUF)
        print("\n[2] SOUL IS GENERATING...")
        response = await soul_text.generate_response(user_input=user_input, goal=plan['goal'], vad=updated_vad, bio = memory.get_bio(), mode=mode)
        
        
        
        print(f"\n[NEURO] > {response}")
        memory.add_chat("user", user_input)
        memory.add_chat("assistant", response)
        
        memory.commit_fact("last_vad_state", str(updated_vad))
        
        memory.print_short_term()
        
        if len(memory.short_term) % 3 == 0:
            print("\n [Indexing long-term memory...]")
            memory.run_librarian(current_vad=updated_vad)
        # STEP C: CHECK BIO
        bio = memory.get_bio()
        print(f"\n PERSISTENT BIO: {bio}")

if __name__ == "__main__":
    asyncio.run(integrated_test())