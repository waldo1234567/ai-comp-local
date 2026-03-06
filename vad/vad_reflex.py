import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import random

class VADReflex:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.state = np.array([0.0, 0.0, 0.0]) 
        self.base_state = np.array([0.1, -0.1, 0.5])
        self.inertia = 0.4
        self.decay = 0.98 
        self.memory = []
        
    def get_text_reflex(self, user_input):
        if not user_input: 
            return self.state.tolist()
        
        scores = self.analyzer.polarity_scores(user_input)
        print(f"analyzer scores : {scores}")
        v_impulse = np.sign(scores['compound']) * abs(scores['compound']) ** 0.7
        
        exclaims = user_input.count('!') + user_input.count('?')
        caps_ratio = sum(1 for c in user_input if c.isupper()) / max(len(user_input), 1)
        word_count = len(user_input.split())
        
        a_impulse = 0.0
        if exclaims >= 2 or caps_ratio > 0.5:
            a_impulse = 0.8  # Manic
        elif word_count > 15:
            a_impulse = 0.4  # Wound up
        elif len(user_input) < 10:
            a_impulse = -0.3  # Low energy
        else:
            a_impulse = 0.0
            
        # Dominance: questions = low D (probing), statements = high D
        d_impulse = -0.4 if "?" in user_input else 0.3
        if any(cmd in user_input.lower() for cmd in ['do this', 'run', 'execute', 'now']):
            d_impulse = -0.6  # User giving orders = she feels controlled = reacts
        
        target = np.array([v_impulse, a_impulse, d_impulse])
        
        # Apply impulse with momentum
        self.state = (self.state * self.inertia) + (target * (1 - self.inertia))
        
        # Clamp hard to extremes occasionally
        if random.random() < 0.1:  # 10% chance to snap to extreme
            self.state += np.random.choice([-0.3, 0.3], size=3)
        
        return self._apply_decay()
    
    def _apply_decay(self):
        self.state *= self.decay
        self.state = np.clip(self.state, -1.0, 1.0)
        return [round(x, 2) for x in self.state.tolist()]
    
    def manual_nudge(self, v=None, a=None, d=None):
        if v is not None: self.state[0] = v
        if a is not None: self.state[1] = a  
        if d is not None: self.state[2] = d