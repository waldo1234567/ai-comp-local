import difflib
import re

class ContextOptimizer:
    @staticmethod
    def clean_fact(fact_text, topic=None):
        """
        Clean fact by removing redundancy.
        
        Input: "PewDiePie is Swedish YouTuber: PewDiePie, is a Swedish YouTuber"
        Output: "Swedish YouTuber"
        
        Input: "PewDiePie use of anti-Semitic imagery: The controversy..."
        Output: "The controversy..."
        """
        if not fact_text:
            return ""
        
        text = fact_text.strip()
        
        # Split on first ":"
        if ":" in text:
            parts = text.split(":", 1)
            before = parts[0].strip()
            after = parts[1].strip()
            
            # If after starts with topic name again, remove it
            if topic and after.lower().startswith(topic.lower()):
                after = after[len(topic):].strip()
                if after.startswith(","):
                    after = after[1:].strip()
                if after.startswith("is"):
                    after = after[2:].strip()
            
            # If before is "X is Y" and after is "X is Y", return just "Y" part from before
            if " is " in before:
                return before.split(" is ", 1)[1].strip()
            
            return after if len(after) > 5 else before
        
        return text
    
    @staticmethod
    def ultra_compress(text, max_chars=150):
        """Take first sentence or first max_chars."""
        if not text:
            return ""
        
        # Get first sentence
        if "." in text:
            first = text.split(".")[0].strip()
            if len(first) > 10:  # Make sure it's a real sentence
                text = first
        
        if len(text) > max_chars:
            text = text[:max_chars-3] + "..."
        
        return text
    
    @staticmethod
    def deduplicate(items, threshold=0.80):
        """Remove similar items."""
        if not items:
            return []
        
        unique = []
        for item in items:
            clean = re.sub(r"\\s+", " ", item).strip().lower()
            is_dup = False
            for u in unique:
                u_clean = re.sub(r"\\s+", " ", u).strip().lower()
                if difflib.SequenceMatcher(None, clean, u_clean).ratio() > threshold:
                    is_dup = True
                    break
            if not is_dup:
                unique.append(item)
        return unique