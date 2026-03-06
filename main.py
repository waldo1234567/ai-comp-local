import asyncio

import chromadb
from model_manager.model_manager import ModelManager
from orchestrator.orchestrator import Orchestrator
from reasoning.reasoning_engine_v2 import ReasoningEngine
from memory_management.memory_management import MemoryEngine
from system_pulse import SystemPulse
from vad.vad_reflex import VADReflex
from memory_management.knowledge_base import KnowledgeBase
import json
from pathlib import Path

CHROMA_PATH = "D:/AI_Training/chroma_db"
COLLECTION_NAME = "neuro_knowledge"

def load_config(config_path='config.json'):
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Config file '{config_path}' not found. Using defaults.")
        return None
    except json.JSONDecodeError as e:
        print(f"Error parsing config: {e}. Using defaults.")
        return None
    

def build_model_registry(config):
    if config and "models" in config:
        return {
            name: {
                "path" : model_config["path"],
                "n_gpu_layers": model_config.get("n_gpu_layers", -1),
                "n_ctx": model_config.get("n_ctx", 2048)
            }
            for name, model_config in config["models"].items()
        }
        

class AsyncInputHandler:
    def __init__(self):
        self.input_queue = asyncio.Queue()
        
    async def get_input(self, prompt):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: input(prompt))
    
async def main():
    config = load_config()
    
    model_registry = build_model_registry(config)
    
    memory_config = config.get("memory", {}) if config else {}
    db_path = memory_config.get("db_path", "D:/AI_Training/test_neuro.db")

    try:
        print("Model Manager..")
        model_manager = ModelManager(model_registry)
        
        print("Memory Engine..")
        memory = MemoryEngine(db_path=db_path)
        
        print("System Pulse..")
        pulse = SystemPulse()
        
        print("VAD Reflex..")
        reflex = VADReflex()
        
        print("Knowledge Base..")
        knowledge_base = KnowledgeBase(client_path = CHROMA_PATH , collection = COLLECTION_NAME)
        
        print(" Orchestrator..")
        orchestrator =Orchestrator(model_manager, memory, reflex, pulse, knowledge_base)
        
        
        
        bio = memory.get_bio()
        
        if bio:
            print("\n User Profile:")
            for key, value in list(bio.items())[:5]:
                print(f"   {key}: {value}")
            if len(bio) > 5:
                print(f"   ... and {len(bio) - 5} more")
                
        last_summary = memory.get_last_summary()
        
        if last_summary != "No previous sessions recorded.":
            print(f"\nLast session: {last_summary[:80]}...")
            
        current_vad = memory.load_last_mood()
        print(f"\nMood state: {current_vad}")
        
        input_handler = AsyncInputHandler()
        
        interaction_count = 0
        
        while True:
            try:
                user_input = await input_handler.get_input("\n[Waldo] > ")
                user_input = user_input.strip()
                
                if user_input.lower() in ['exit', 'quit']:
                    break
                
                if user_input.lower() == "status":
                    print(f"\n System Status:")
                    print(f"   Interactions: {interaction_count}")
                    print(f"   Active model: {model_manager.active_model_name or 'None'}")
                    print(f"   Background tasks: {len(orchestrator.active_tasks)}")
                    print(f"   Short-term memory: {len(memory.short_term)} messages")
                    pulse_data = pulse.full_pulse()
                    print(f"   CPU: {pulse_data['hardware']['cpu_usage']}")
                    print(f"   Active window: {pulse_data['active_app']}")
                    continue
                
                if not user_input:
                    continue
                
                print()
                
                response = await orchestrator.handle_user_input(user_input)
                interaction_count += 1
                
                print(f"\n[NEURO] > {response}")
                
            except KeyboardInterrupt:
                print("\n\n[NEURO] > Rude. But fine, I'll go.")
                break
            
            except Exception as e:
                print(f"\n Error processing input: {e}")
                import traceback
                traceback.print_exc()
                print("\n[NEURO] > Something broke. Not my fault, obviously.")
        
        if orchestrator.active_tasks:
            print("\n Waiting for background tasks to complete...")
            await asyncio.gather(*orchestrator.active_tasks.values(), return_exceptions=True)        
            
        print("\n Cleaning up...")
        model_manager.unload_model()
        
        if config and config.get("system", {}).get("auto_archive", True):
            print("Archiving session...")
            try:
                current_vad = memory.load_last_mood()
                memory.run_librarian(current_vad=current_vad)
                print(" Session archived")
            except Exception as e:
                print(f" Archival failed: {e}")
        
        print("\n Shutdown complete. See you next time.")
        
    except Exception as e: 
        print(f"\n Critical error during initialization: {e}")
        if config and config.get("system", {}).get("debug_mode", False):
            import traceback
            traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = asyncio.run(main())
    exit(exit_code)
    
                 