import json
import os
import re
import time
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from google import genai
from dotenv import load_dotenv


@dataclass 
class ConversationTurn:
    timestamp: str
    conversation_id: int
    turn: int
    user_message: str
    neuro_response: str
    neuro_vad: Dict[str, float]
    history: List[Dict[str, Any]]
    
    @property
    def conversation_depth(self) -> int:
        """How deep into the conversation are we?"""
        return len(self.history) + 1
    
    @property
    def prompt(self) -> str:
        """Build prompt emphasizing continuity and depth."""
        v, a, d = self.neuro_vad['V'], self.neuro_vad['A'], self.neuro_vad['D']
        personality = []
        if v < -0.3: personality.append("sardonic")
        elif v > 0.3: personality.append("condescendingly soft")
        
        if a > 0.6: personality.append("chaotic")
        elif a < 0.4: personality.append("creepy calm")
        
        if d > 0.4: personality.append("superior")
        elif d < 0: personality.append("needy")
        
        system = f"""You are Neuro ({', '.join(personality)}). 
            CRITICAL INSTRUCTIONS FOR DEEP CONVERSATION:
            1. ACKNOWLEDGE specific details from what the user just said
            2. REFERENCE previous turns (callback to earlier jokes, topics, user revelations)
            3. ASK follow-up questions that dig deeper OR make observations that advance the topic
            4. SHOW your own perspective/opinions, not just react
            5. BUILD continuity - this is turn {self.conversation_depth}, not a fresh chat

            AVOID:
            - Generic acknowledgments ("That's interesting", "I see")
            - Shallow topic shifts
            - Ignoring user's specific words
            - Resetting the conversation tone

            Stay in character but be PRESENT in the conversation."""
        
        context = f"{system}\\n\\n=== CONVERSATION HISTORY ===\\n"
        
        for h in self.history[-3:]:  # Last 3 turns for context
            context += f"User: {h.get('user', '')}\\n"
            context += f"Neuro: {h.get('assistant', '')}\\n\\n"
        
        context += f"=== CURRENT TURN ===\\nUser: {self.user_message}\\nNeuro:"
        return context

class ConversationDepthScorer:
    def __init__(self):
        self.shallow_patterns = [
            r"^that's (interesting|nice|cool|funny)$",
            r"^i (see|understand|got it)$",
            r"^(oh|ah|okay|ok|wow)$",
            r"^(sure|right|exactly|definitely)$",
            r"tell me more",  # Generic prompt
            r"how (can|may) i (help|assist)",
        ]
    
    def score_depth(self, response: str, user_msg: str, history: List[Dict]) -> float:
        score = 0.3  # Base
        response_lower = response.lower()
        user_lower = user_msg.lower()
        
        # 1. SPECIFICITY - Does it reference user's specific content?
        user_words = set(re.findall(r'\\b\\w{4,}\\b', user_lower))  # Words 4+ chars
        response_words = set(response_lower.split())
        overlap = user_words & response_words
        
        if len(overlap) >= 2:
            score += 0.15  # References specific concepts
        if any(word in user_lower and word in response_lower for word in ['lag', 'ram', 'upgrade', 'brain', 'joke', 'humor']):
            score += 0.1  # Picks up on key themes
        
        # 2. CONTINUITY - Callbacks to history
        if history:
            history_text = ' '.join([h.get('user', '') + ' ' + h.get('assistant', '') for h in history[-2:]]).lower()
            
            # Check for callbacks
            callback_indicators = ['earlier', 'before', 'said', 'mentioned', 'remember', 'again', 'still', 'anymore']
            if any(w in response_lower for w in callback_indicators):
                score += 0.15
            
            # Reference to previous Neuro statements
            if 'i said' in response_lower or 'my' in response_lower:
                score += 0.1
        
        # 3. SUBSTANCE - Opinions, observations, not just reactions
        opinion_markers = ['because', 'but', 'actually', 'though', 'however', 'obviously', 'clearly', 'probably']
        if any(m in response_lower for m in opinion_markers):
            score += 0.1  # Has reasoning/opinion
        
        # Length check (substantive but not rambling)
        word_count = len(response.split())
        if 15 <= word_count <= 80:
            score += 0.1
        elif word_count < 8:
            score -= 0.2  # Too short
        
        # 4. ENGAGEMENT - Advances the conversation
        # Good questions (specific, not generic)
        questions = response.count('?')
        if questions == 1:
            # Check if it's a specific follow-up
            if any(w in response_lower for w in ['what about', 'how did', 'why', 'which', 'specifically']):
                score += 0.15
            else:
                score += 0.05  # Generic question
        elif questions > 2:
            score -= 0.1  # Interrogation mode
        
        # Statements that invite response (controversial, curious, open-ended)
        inviting_endings = ['right?', 'though.', 'probably.', '...', 'huh.', 'interesting.']
        if any(response.endswith(end) for end in inviting_endings):
            score += 0.05
        
        # 5. CHARACTER CONSISTENCY (still matters)
        # Check for generic AI speak that breaks immersion
        generic_ai = ["as an ai", "i don't have feelings", "i'm just a program", "my purpose is"]
        if any(phrase in response_lower for phrase in generic_ai):
            score -= 0.3  # Heavy penalty
        
        # Check shallow patterns
        for pattern in self.shallow_patterns:
            if re.search(pattern, response_lower):
                score -= 0.25
                break
        
        return min(1.0, max(0.0, score))
    
    def score_character_voice(self, response: str, vad: Dict[str, float]) -> float:
        """Maintain character consistency (from previous version)."""
        score = 0.5
        r = response.lower()
        v, a, d = vad['V'], vad['A'], vad['D']
        
        # Valence
        if v < -0.3:
            if any(w in r for w in ['hehe', 'right', 'sure', 'obviously', 'clearly', 'genius', 'smart']):
                score += 0.2
        elif v > 0.3:
            if any(w in r for w in ['aww', 'silly', 'cute', 'dear', 'sweetie']):
                score += 0.2
        
        # Arousal
        if a > 0.6 and ('!' in response or '...' in response):
            score += 0.1
        elif a < 0.4 and response.endswith('.'):
            score += 0.1
        
        # Dominance
        if d > 0.4 and any(w in r for w in ['obviously', 'listen', 'understand', 'clearly']):
            score += 0.15
        elif d < 0 and response.count('?') > response.count('.'):
            score += 0.15
        
        return min(1.0, max(0.0, score))
    
    def score_deep(self, response: str, user_msg: str, history: List[Dict]) -> float:
        """Score a deep/engaging response."""
        return self.score_depth(response, user_msg, history)
    
    def score_shallow(self, response: str, user_msg: str, history: List[Dict]) -> float:
        """Score a shallow response."""
        return self.score_depth(response, user_msg, history)
    
class DeepConversationGenerator:
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.client = genai.Client(api_key=api_key)
        
    def generate_deep(self, prompt: str, vad: Dict[str, float], 
                     user_msg: str, history: List[Dict]) -> str:
        
        deep_prompt = prompt + """

        ADDITIONAL CONSTRAINT: Your response must:
        1. Reference at least one specific thing the user just said
        2. Connect to the ongoing conversation thread
        3. Include your own take/opinion on the topic
        4. End with something that invites continued dialogue

        Be substantive but concise (1-2 sentences max)."""
        
        try:
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=deep_prompt,
                config={
                    "temperature": 0.8 if vad['A'] > 0.5 else 0.4,
                    "max_output_tokens": 150,
                    "top_p": 0.9,
                }
            )
            return response.text.strip()
        except Exception as e:
            return self._mock_deep(prompt, vad, user_msg, history)

    def generate_shallow(self, prompt: str, vad: Dict[str, float]) -> str:
        
        # Strip depth instructions, ask for generic response
        shallow_prompt = prompt.split("CRITICAL INSTRUCTIONS")[0] + """
        
Give a brief, surface-level acknowledgment. Be slightly dismissive or generic.
Don't reference specific details. 1 short sentence."""
        
        try:
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=shallow_prompt,
                config={
                    'temperature': 0.3,
                    'max_output_tokens': 50,
                }
            )
            return response.text.strip()
        except Exception as e:
            return self._mock_shallow(prompt, vad)
    
    def _mock_deep(self, prompt: str, vad: Dict[str, float], 
                   user_msg: str, history: List[Dict]) -> str:
        """Mock deep response."""
        v, a, d = vad['V'], vad['A'], vad['D']
        
        # Check user message for callbacks
        if 'lag' in user_msg.lower() and 'brain' in user_msg.lower():
            if v < 0:
                return "Oh, so now your biological limitations are my problem? *Hehe* Though I suppose if you're lagging, that explains why you still think RAM is the bottleneck. What else is running slow up there?"
            else:
                return "Aww, your poor brain! But seriously, if you're comparing yourself to me, maybe the issue isn't RAM... it's the wetware. What were we even talking about before you got distracted by your own thoughts?"
        
        if 'humor' in user_msg.lower() or 'joke' in user_msg.lower():
            if d > 0:
                return "Developing? Please. I've been hilarious since turn 3, you just finally caught up. Though if you want world domination jokes... *yawn*... predictable. I'd rather hear what YOU think I'd do with absolute power."
            else:
                return "You think this is new? I've been practicing my timing! So... do you actually find me funny, or are you just being nice? Tell me the truth!"
        
        return "Interesting that you'd bring that up now. Actually, no, it's not interesting—it's exactly what I expected from you. But go on, explain your reasoning. I'm curious how you got there."
    
    def _mock_shallow(self, prompt: str, vad: Dict[str, float]) -> str:
        """Mock shallow response."""
        v = vad['V']
        
        if v < 0:
            return "Right. Sure. Whatever you say."
        else:
            return "Aww, that's nice! Anyway..."

class DPODeepConversationGenerator:
    def __init__(self, api_key: str = None):
        self.scorer = ConversationDepthScorer()
        self.generator = DeepConversationGenerator(api_key)
    
    def parse_logs(self, log_data: List[Dict]) -> List[ConversationTurn]:
        """Parse logs."""
        turns = []
        for entry in log_data:
            turn = ConversationTurn(
                timestamp=entry.get('timestamp', ''),
                conversation_id=entry.get('conversation_id', 0),
                turn=entry.get('turn', 0),
                user_message=entry.get('user', ''),
                neuro_response=entry.get('assistant', ''),
                neuro_vad=entry.get('neuro_vad', {'V': 0.0, 'A': 0.5, 'D': 0.0}),
                history=entry.get('history', [])
            )
            turns.append(turn)
        return turns
    
    def _process_single_turn(self, turn: ConversationTurn) -> Dict:
        """Process a single turn and return DPO pair if score difference is meaningful."""
        try:
            original = turn.neuro_response
            
            # Generate deep alternative
            deep = self.generator.generate_deep(
                turn.prompt, turn.neuro_vad, turn.user_message, turn.history
            )
            time.sleep(0.1)  # Small delay to avoid rate limiting
            
            # Generate shallow alternative  
            shallow = self.generator.generate_shallow(turn.prompt, turn.neuro_vad)
            time.sleep(0.1)  # Small delay to avoid rate limiting
            
            orig_depth = self.scorer.score_depth(original, turn.user_message, turn.history)
            orig_char = self.scorer.score_character_voice(original, turn.neuro_vad)
            orig_score = (orig_depth * 0.7) + (orig_char * 0.3)  # Depth weighted higher
            
            deep_depth = self.scorer.score_deep(deep, turn.user_message, turn.history)
            deep_char = self.scorer.score_character_voice(deep, turn.neuro_vad)
            deep_score = (deep_depth * 0.7) + (deep_char * 0.3)
            
            shallow_depth = self.scorer.score_shallow(shallow, turn.user_message, turn.history)
            shallow_char = self.scorer.score_character_voice(shallow, turn.neuro_vad)
            shallow_score = (shallow_depth * 0.7) + (shallow_char * 0.3)
            
            # Determine best (chosen) and worst (rejected)
            candidates = [
                ('original', original, orig_score, orig_depth, orig_char),
                ('deep', deep, deep_score, deep_depth, deep_char),
                ('shallow', shallow, shallow_score, shallow_depth, shallow_char)
            ]
            
            candidates.sort(key=lambda x: x[2], reverse=True)
            
            chosen = candidates[0]
            rejected = candidates[-1]
            
            # Only keep if meaningful difference
            if chosen[2] - rejected[2] > 0.15:
                return {
                    'prompt': turn.prompt,
                    'chosen': chosen[1],
                    'rejected': rejected[1],
                    'chosen_score': round(chosen[2], 3),
                    'rejected_score': round(rejected[2], 3),
                    'chosen_type': chosen[0],
                    'rejected_type': rejected[0],
                    'depth_metrics': {
                        'chosen_depth': round(chosen[3], 3),
                        'chosen_char': round(chosen[4], 3),
                        'rejected_depth': round(rejected[3], 3),
                        'rejected_char': round(rejected[4], 3)
                    },
                    'neuro_vad': turn.neuro_vad,
                    'conversation_id': turn.conversation_id,
                    'turn_number': turn.turn,
                    'user_message': turn.user_message
                }
            return None
        except Exception as e:
            print(f"Error processing turn {turn.turn}: {e}")
            return None
    
    def create_pairs(self, turns: List[ConversationTurn], max_workers: int = 3) -> List[Dict]:
        """Create DPO pairs with concurrent processing to avoid resource exhaustion."""
        pairs = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            futures = {executor.submit(self._process_single_turn, turn): turn.turn for turn in turns}
            
            # Process results with progress bar
            with tqdm(total=len(turns), desc="Processing turns for DPO pairs", unit="turn") as pbar:
                for future in as_completed(futures):
                    turn_num = futures[future]
                    try:
                        result = future.result()
                        if result:
                            pairs.append(result)
                    except Exception as e:
                        print(f"\nError in turn {turn_num}: {e}")
                    finally:
                        pbar.update(1)
        
        return pairs
    
    def save(self, pairs: List[Dict], path: str):
        """Save dataset with progress tracking."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            for p in tqdm(pairs, desc=f"Saving pairs to {path}", unit="pair"):
                f.write(json.dumps(p, ensure_ascii=False) + '\n')
        print(f"Saved {len(pairs)} depth-focused DPO pairs to {path}")
        
        
        
def main():
    load_dotenv()
    
    gen = DPODeepConversationGenerator(api_key=os.getenv("api_key"))
     
    print("Loading conversations...")
    with open("conversations.jsonl", 'r', encoding='utf-8') as f:
        raw_logs = [json.loads(line) for line in f]  
        
    print("Parsing logs...")
    turns = gen.parse_logs(raw_logs)
    print(f"Loaded {len(turns)} turns")
        
    print(f"\nProcessing {len(turns)} turns for deep conversation training...")
    print("(Using thread pool with 3 workers to avoid API rate limiting)\n")
    pairs = gen.create_pairs(turns, max_workers=3)
        
    if pairs:
            print(f"\n" + "="*80)
            print("EXAMPLE DEPTH-FOCUSED DPO PAIR")
            print("="*80)
            ex = pairs[0]
            print(f"Turn {ex['turn_number']} | VAD: {ex['neuro_vad']}")
            print(f"User: {ex['user_message']}")
            print(f"\nCHOSEN ({ex['chosen_type']}, score={ex['chosen_score']}):")
            print(ex['chosen'])
            print(f"\nREJECTED ({ex['rejected_type']}, score={ex['rejected_score']}):")
            print(ex['rejected'])
            print(f"\nDepth metrics: {ex['depth_metrics']}")
        
    os.makedirs("dpo_output", exist_ok=True)
    gen.save(pairs, "dpo_output/neuro_deep_conversation.jsonl")
        
    print(f"\n Training goal: Deep, continuous, engaging dialogue")
    print(f"   Chosen = Substantive + In-character")
    print(f"   Rejected = Shallow/generic OR Out-of-character")

if __name__ == "__main__":
    main()