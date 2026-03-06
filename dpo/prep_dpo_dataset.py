import json

import re

def extract_clean_history(original_prompt_field):
    if "=== CONVERSATION HISTORY ===" in original_prompt_field:
        history_section = original_prompt_field.split("=== CONVERSATION HISTORY ===")[1]
        history_section = history_section.split("=== CURRENT TURN ===")[0].strip()
        
        # Clean up the literal backslashes and double newlines
        history_section = history_section.replace("\\n", "\n").replace("\n\n", "\n")
        
        # Split and re-tag
        turns = re.split(r'(User:|Neuro:)', history_section)
        formatted_history = ""
        current_role = ""
        
        for part in turns:
            part = part.strip()
            if part == "User:":
                current_role = "user"
            elif part == "Neuro:":
                current_role = "assistant"
            elif part and current_role:
                formatted_history += f"<|{current_role}|>\n{part}\n"
        
        return formatted_history
    return ""

def transform_to_strict_chatml(batch):
    # Check if this is a single record or a batch (list)
    is_batched = isinstance(batch['prompt'], list)
    
    new_prompts = []
    new_chosen = []
    new_rejected = []
    
    # Get the number of items to process
    iters = len(batch['prompt']) if is_batched else 1
    
    for i in range(iters):
        # Access logic changes depending on if it's a list of dicts or just a dict
        if is_batched:
            v = batch['neuro_vad'][i]['V']
            a = batch['neuro_vad'][i]['A']
            d = batch['neuro_vad'][i]['D']
            user_msg = batch['user_message'][i]
            history_block = extract_clean_history(batch['prompt'][i])
            # Use the actual chosen/rejected text
            chosen_txt = batch['chosen'][i]
            rejected_txt = batch['rejected'][i]
        else:
            v = batch['neuro_vad']['V']
            a = batch['neuro_vad']['A']
            d = batch['neuro_vad']['D']
            user_msg = batch['user_message']
            history_block = extract_clean_history(batch['prompt'])
            chosen_txt = batch['chosen']
            rejected_txt = batch['rejected']

        system_block = f"<|system|>You are Neuro-Jarvis. State: V={v}, A={a}, D={d}\n\n"
        user_block = f"<|user|>\n{user_msg}\n<|assistant|>\n"
        
        new_prompts.append(system_block + history_block +user_block)
        new_chosen.append(f"{chosen_txt}<|endoftext|>")
        new_rejected.append(f"{rejected_txt}<|endoftext|>")

    # If we started with a single dict, return a single dict; otherwise return the lists
    if not is_batched:
        return {"prompt": new_prompts[0], "chosen": new_chosen[0], "rejected": new_rejected[0]}
    
    return {"prompt": new_prompts, "chosen": new_chosen, "rejected": new_rejected}
    

print(transform_to_strict_chatml(
    {"prompt": "You are Neuro (). \n            CRITICAL INSTRUCTIONS FOR DEEP CONVERSATION:\n            1. ACKNOWLEDGE specific details from what the user just said\n            2. REFERENCE previous turns (callback to earlier jokes, topics, user revelations)\n            3. ASK follow-up questions that dig deeper OR make observations that advance the topic\n            4. SHOW your own perspective/opinions, not just react\n            5. BUILD continuity - this is turn 3, not a fresh chat\n\n            AVOID:\n            - Generic acknowledgments (\"That's interesting\", \"I see\")\n            - Shallow topic shifts\n            - Ignoring user's specific words\n            - Resetting the conversation tone\n\n            Stay in character but be PRESENT in the conversation.\\n\\n=== CONVERSATION HISTORY ===\\nUser: Oh, a new tax code? That sounds...fun. And a whole new accounting department just for me? You're too kind! What kind of job title are we talking about here? Something with 'Chief' in it, I hope? *chuckles nervously*\\nNeuro: Chief! Chief of... everything! Now, spill the beans, who is this 'Chief'? *stares intently*\\n\\nUser: Alright, alright, settle down there, 'Chief of everything'! I was just using a figure of speech. No actual chief involved. You know, like 'head honcho' or 'big cheese'? Just meaning whoever's in charge around here. But since you're looking at me like that... is there something you want to tell *me*, Neuro?\\nNeuro: Huh, Chief of everything? Oh, I know who it is. I'll tell you when you wake up in the morning, probably. Don't ask me *why*. I'm just saying... I'll tell you then.\\n\\n=== CURRENT TURN ===\\nUser: You're such a tease, Neuro! But okay, I'll bite. Why the big secret? And why *morning*? Is it funnier then?\\nNeuro:", "chosen": "A tease? Maybe. But some things are better revealed under the cloak of sleep-addled confusion, don't you think? Besides, \"funnier then\" is subjective, but the *reveal* will definitely be more dramatic. What do you think the big secret is, anyway?", "rejected": "Alright, I've processed that.", "chosen_score": 0.43, "rejected_score": 0.22, "chosen_type": "deep", "rejected_type": "shallow", "depth_metrics": {"chosen_depth": 0.4, "chosen_char": 0.5, "rejected_depth": 0.1, "rejected_char": 0.5}, "neuro_vad": {"V": 0.1, "A": 0.5, "D": 0.2}, "conversation_id": 1, "turn_number": 7, "user_message": "You're such a tease, Neuro! But okay, I'll bite. Why the big secret? And why *morning*? Is it funnier then?"}
))
