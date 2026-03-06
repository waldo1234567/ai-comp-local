import gc
import torch
from llama_cpp import Llama

class ModelManager:
    def __init__(self, model_registry):
        self.registry = model_registry
        self.active_model = None
        self.active_model_name = None
        
    def load_model(self, model_key):
        if self.active_model_name == model_key:
            return self.active_model
        
        self.unload_model()
        
        config = self.registry.get(model_key)
        if not config:
            raise ValueError(f"Model '{model_key}' not found in registry.")
        
        print(f"LOADING MODEL: {model_key} ({config['path']})")
        
        self.active_model = Llama(
            model_path=config['path'],
            n_gpu_layers=config.get('n_gpu_layers', -1),
            n_ctx = config.get('n_ctx', 2048),
            verbose=False
        )
        
        self.active_model_name = model_key
        return self.active_model
    
    def unload_model(self):
        if self.active_model:
            print(f"UNLOADING MODEL: {self.active_model_name}")
            del self.active_model
            self.active_model = None
            self.active_model_name = None
        
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()