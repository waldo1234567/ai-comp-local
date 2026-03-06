import numpy as np

class VADEngine:
    def __init__(self):
        self.state = np.array([0.5, 0.5, 0.5]) 
        self.momentum = 0.7 
        self.baseline = np.array([0.4, 0.4, 0.6])
        
    def process_nudge(self, nudge_vector):
        target_state = self.state + np.array(nudge_vector)
        self.state = (self.state * self.momentum) + (target_state * (1 - self.momentum))
        self.state = (self.state * 0.95) + (self.baseline * 0.05)
        self.state = np.clip(self.state, 0.0, 1.0)
        
        return [round(float(x), 2) for x in self.state]
    
    def format_for_soul(self):
        v, a, d = self.state
        return f"VAD: [{v:.2f}, {a:.2f}, {d:.2f}]"