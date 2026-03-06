import asyncio
import pickle
from tools.tools_registry import registry
import re
import json
from datetime import datetime

class Orchestrator:
    """
    Optimized dual-state orchestrator with:
    - Persistent soul model (stays loaded for conversation)
    - Classifier only loaded when needed for tasks
    - Robust JSON parsing
    - True concurrent conversation + task execution
    """
    
    def __init__(self, model_manager, memory, reflex, pulse, knowledge_base=None):
        self.manager = model_manager
        self.memory = memory
        self.reflex = reflex
        self.pulse = pulse
        self.knowledge_base = knowledge_base
        
        # Keep soul loaded for fast responses
        self.soul_loaded = False
        
        # Task management
        self.active_tasks = {}
        self.task_results = {}
        
        # Conversation management
        self.conversation_stack = []
        self.current_topic = None
        self.followup_depth = 0
        self.expects_followup = False
        
        # Performance optimization
        self.last_input_time = datetime.now()
        
    async def handle_user_input(self, user_input):
        """
        Optimized routing with persistent soul model.
        """
        current_vad = self.reflex.get_text_reflex(user_input)
        print(f"Current VAD: {current_vad}")
        self.last_input_time = datetime.now()
        
        # Quick task detection heuristic (before loading classifier)
        #has_task_keywords = any(kw in user_input.lower() for kw in [
        #    'search', 'find', 'look up', 'debug', 'read', 'write', 
        #    'commit', 'run', 'execute', 'list', 'show me'
        #])
        
        # DECISION 1: Does this look like a task request?
        #if has_task_keywords and not self._is_casual_mention(user_input):
            # Might be a task - need classifier to confirm
        #    return await self._handle_potential_task(user_input, current_vad)
        
        # DECISION 2: Pure conversation - keep soul loaded
        return await self._handle_conversation(user_input, current_vad)
    
    def _expand_query(self, user_input):
        query_lower = user_input.lower().strip()
        
        pronoun_starter = ['he ', 'him ', 'his ', 'she ', 'her ', 'it ', 'its ', 'they ', 'them ', 'their ']
        vague_starters = ['how is', 'how are', 'what about', 'tell me more', 'i wonder', 'do you think']
        
        needs_context = any(query_lower.startswith(p) for p in pronoun_starter + vague_starters)

        if needs_context and self.memory.knowledge_queue:
            recent_topic = self.memory.knowledge_queue[-1]["topic"].replace("_", " ")
            expanded = f"{recent_topic} {user_input}"
            print(f"[Resolved: '{user_input}' -> '{expanded[:60]}...']")
            return expanded
        
        return user_input

    def _extract_topic_dynamic(self, query):
        stop_words = {'what', 'who', 'where', 'when', 'why', 'how', 'is', 'are', 'do', 'does', 
                      'can', 'could', 'would', 'should', 'will', 'about', 'think', 'know', 
                      'tell', 'me', 'you', 'your', 'the', 'a', 'an', 'have', 'seen', 'like'}
        
        words = [w for w in query.lower().split() if w not in stop_words and len(w) > 2]
        
        # Check against her retained topics first
        for entry in self.memory.knowledge_queue:
            existing = entry["topic"].lower()
            if existing in query.lower():
                return entry["topic"]
        
        # New topic from content words
        if not words:
            return "general"
        
        # First 2 meaningful words
        topic = "_".join(words[:2]) if len(words) >= 2 else words[0]
        return re.sub(r'[^\w_]', '', topic)[:30]
    
    def _expand_query_with_graph(self, user_input):
        graph_path = "D:/AI_Training/ext_knowledge/neuro_logic_map.gpickle"
        try:
            with open(graph_path, 'rb') as f:
                G = pickle.load(f)
        except:
            return user_input
        query_lower = user_input.lower()
        found_entities = []
        related_terms = []
        
        for node in G.nodes():
            node_str = str(node).lower()
            if node_str in query_lower:
                found_entities.append(node)
                
                for neighbor in G.neighbors(node):
                    related_terms.append(str(neighbor))
        
        if not found_entities:
            return user_input
        
        enhanced_query = f"{user_input} {' '.join(related_terms[:8])}"
        
        print(f"[Graph-Augmented Query]: {enhanced_query}")
        return enhanced_query
        
    
    def _is_casual_mention(self, user_input):
        """
        Detect if task keywords are used casually in conversation.
        "I like to search for things" vs "Search for X"
        """
        casual_patterns = [
            r'i (like|love|enjoy|want) to \w+',
            r'(what|how|why|when) (do|does|did) (you|i)',
            r'tell me about',
            r'what (is|are)',
        ]
        
        user_lower = user_input.lower()
        return any(re.search(pattern, user_lower) for pattern in casual_patterns)
    
    async def _handle_conversation(self, user_input, vad):
        """
        Pure conversation path - soul stays loaded.
        """
        # Ensure soul is loaded
        if not self.soul_loaded:
            self.manager.load_model("soul")
            self.soul_loaded = True
        
        try:
            search_results = self.knowledge_base.hybrid_search(user_input) # type: ignore
            print(f"Search results: {search_results}")
            if search_results['facts'] or search_results['takes']:
                topics_list = search_results['topics']
                if topics_list:
                    topic_str = topics_list[0]  
                    safe_topic = re.sub(r'[^\w\s-]', '', topic_str).strip().lower().replace(' ', '_')[:40]
                else:
                    safe_topic = "general"
                    
                self.memory.retain_knowledge(
                    facts=search_results['facts'], 
                    takes=search_results['takes'], 
                    topic=safe_topic,
                    context_str=search_results['context_str']
                )
                    
        except Exception as e:
            print(f"[Knowledge search failed: {e}]")
            knowledge_context = ""
            
        knowledge_context = self.memory.get_knowledge_context()
        if knowledge_context:
            print(f"Active knowledge:\n{knowledge_context}...\n")
        history = self.memory.get_recent_chat_string(limit=5)
        bio = self.memory.get_bio()
        bio_str = ", ".join([f"{k}: {v}" for k, v in bio.items()]) if bio else ""
        
        v,a,d = vad
        print(f"Current VAD: [{v}, {a}, {d}]")
        
        print(f"History for convo:\n{history}\n")
        
        observations = [m['content'] for m in self.memory.short_term if m['role'] == 'system']
        obs_str = "\n".join(observations[-2:])
        
        # Build conversation context
        conversation_context = ""
        if self.current_topic:
            conversation_context = f"[Current topic: {self.current_topic.get('subject', 'general')}]"
        
        task_context = ""
        if self.active_tasks:
            task_context = f"\n[You have {len(self.active_tasks)} task(s) running in background]"
        
        prompt = f"""<|system|>
        You are Neuro-Jarvis. Natural conversation mode. State: V = {v:.1f}, A = {a:.1f}, D = {d:.1f}.
        USER_INFO: {bio_str}
        
        {knowledge_context if knowledge_context else "No specific knowledge active."}
        
        RECENT_CONVERSATION:
        {history}

        <|user|>
        {user_input}

        <|assistant|>
        """
        
        raw_response = await self._generate_with_soul(prompt, max_tokens=120, temperature=1.1,top_p=0.92,repitition_penalty=1.15)
        clean_response = raw_response.strip()
        # Update memory
        self.memory.add_chat("user", user_input)
        self.memory.add_chat("assistant", clean_response)
        
        # Track topic
        self._update_topic(user_input, clean_response)
        
        # Check if expecting followup
        self.expects_followup = "?" in clean_response
        
        return clean_response
    
    async def _handle_potential_task(self, user_input, vad):
        """
        Task detected - use classifier to confirm, then handle.
        """
        # Load classifier temporarily
        classifier = self.manager.load_model("classifier")
        self.soul_loaded = False
        
        intent = self._get_intent(classifier, user_input)
        print(f"Intent: {intent}")
        
        # Unload classifier, load soul
        self.manager.unload_model()
        self.manager.load_model("soul")
        self.soul_loaded = True
        
        if "TASK" not in intent:
            # False alarm - actually just conversation
            return await self._handle_conversation(user_input, vad)
        
        # Real task - acknowledge and start background execution
        return await self._handle_task_request(user_input, intent, vad)
    
    async def _handle_task_request(self, user_input, intent, vad):
        """
        Acknowledge task and start background execution.
        """
        history = self.memory.get_recent_chat_string(limit=3)
        
        conversation_hint = ""
        if self.current_topic:
            conversation_hint = f"\n[You were talking about: {self.current_topic.get('subject', 'general')}]"
        
        prompt = f"""<|system|>
        You are Neuro-Jarvis. User asked you to do a task.

        [VAD: {vad}]
        {conversation_hint}

        RECENT_CONVERSATION:
        {history}

        USER REQUEST: "{user_input}"

        RULES:
        - Acknowledge you'll do it (casually, in character)
        - ONE sentence only
        - Examples:
        * "Fine, searching for that now."
        * "Alright, on it."
        * "Okay, give me a sec."
        - Don't be overly formal

        <|assistant|>
        """
        
        acknowledgment = await self._generate_with_soul(prompt, max_tokens=30, temperature=0.8)
        
        # Update memory
        self.memory.add_chat("user", user_input)
        self.memory.add_chat("assistant", acknowledgment)
        
        # Start background task
        task_id = f"task_{datetime.now().timestamp()}"
        task = asyncio.create_task(
            self._execute_background_task(user_input, intent, vad, task_id)
        )
        self.active_tasks[task_id] = task
        
        print(f"Started background task {task_id}")
        
        return acknowledgment
    
    async def _execute_background_task(self, user_input, intent, vad, task_id):
        """
        Execute task in background without blocking conversation.
        """
        try:
            print(f"\n[Background] Task {task_id} executing...")
            
            # Unload soul temporarily for task execution
            if self.soul_loaded:
                self.manager.unload_model()
                self.soul_loaded = False
            
            # Load classifier for tool selection
            classifier = self.manager.load_model("classifier")
            
            if intent == "SIMPLE_TASK":
                result = await self._handle_simple_task_bg(classifier, user_input)
            else:
                result = await self._handle_complex_task_bg(classifier, user_input)
            
            # Reload soul
            self.manager.unload_model()
            self.manager.load_model("soul")
            self.soul_loaded = True
            
            # Store result
            self.task_results[task_id] = result
            observation_text = f"SYSTEM_OBSERVATION: Task {task_id} result: {result['result']}"
            self.memory.add_chat("system", observation_text)
            # Generate completion message
            completion_msg = await self._generate_task_completion(user_input, result, vad)
            
            # Smart interrupt
            if self._should_interrupt():
                print(f"\n [NEURO] > {completion_msg}\n")
                print("[Waldo] > ", end="", flush=True)
                self.memory.add_chat("assistant", completion_msg)
            else:
                print(f"[Background] Task {task_id} completed silently")
                self.task_results[task_id]['silent_message'] = completion_msg
            
            del self.active_tasks[task_id]
            
        except Exception as e:
            print(f"\n[Background] Task {task_id} failed: {e}")
            import traceback
            traceback.print_exc()
    
    async def _handle_simple_task_bg(self, classifier, user_input):
        """Execute single tool"""
        decision = self._get_tool_decision_robust(classifier, user_input)
        
        if decision.get("action") not in registry.tools:
            return {"success": False, "error": "Invalid tool"}
        
        tool_name = decision["action"]
        params = decision.get("parameters", {})
        
        print(f"[Background] Executing: {tool_name} with {params}")
        
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: registry.tools[tool_name]['func'](**params)
            )
            print(f"✅ [Background] Tool completed")
            return {"success": True, "tool": tool_name, "result": str(result)[:500]}
        except Exception as e:
            print(f"[Background] Tool error: {e}")
            return {"success": False, "tool": tool_name, "error": str(e)}
    
    async def _handle_complex_task_bg(self, classifier, user_input):
        """Execute multi-step workflow"""
        # Unload classifier, load planner
        self.manager.unload_model()
        planner = self.manager.load_model("planner")
        
        pulse_data = self.pulse.full_pulse()
        plan = self._generate_plan_robust(planner, user_input, pulse_data)
        
        # Unload planner, load classifier for execution
        self.manager.unload_model()
        classifier = self.manager.load_model("classifier")
        
        steps = plan.get('steps', [])
        if not steps:
            return {"success": False, "error": "No valid plan"}
        
        print(f" [Background] Executing {len(steps)} steps")
        
        results = []
        for i, step in enumerate(steps, 1):
            if step.get('action') not in registry.tools:
                results.append({"step": i, "error": "Invalid tool"})
                continue
            
            tool_name = step['action']
            params = step.get('parameters', {})
            
            try:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: registry.tools[tool_name]['func'](**params)
                )
                results.append({"step": i, "tool": tool_name, "result": str(result)[:300]})
            except Exception as e:
                results.append({"step": i, "tool": tool_name, "error": str(e)})
        
        return {"success": True, "plan": plan, "results": results}
    
    def _get_tool_decision_robust(self, classifier, user_input):
        """
        Robust tool selection with better JSON parsing.
        """
        tool_menu = registry.get_tool_menu()
        
        prompt = f"""You are a tool selector. Pick ONE tool.
        TOOLS:
        {tool_menu}

        USER: "{user_input}"

        RULES:
        - Return ONLY valid JSON
        - Match keywords carefully
        - Extract parameters from input

        Format: {{"action": "tool_name", "parameters": {{"key": "value"}}}}

        JSON:"""
        
        try:
            output = classifier(prompt, max_tokens=150, temperature=0.1,  stop=["}\n", "} "])
            text = output['choices'][0]['text'].strip()
            
            print(f"Tool selection raw: {text}")
            if "}" in text:
                text = text[:text.find("}") + 1]
            # FIX 1: Remove trailing characters after final }
            # Find first { and last }
            first_brace = text.find('{')
            last_brace = text.rfind('}')
            
            if first_brace != -1 and last_brace != -1:
                text = text[first_brace:last_brace+1]
            
            # FIX 2: Clean up common issues
            text = text.replace('}\n}', '}')  # Double closing braces
            text = text.replace('}}', '}')    # Duplicate braces
            text = re.sub(r',\s*}', '}', text)  # Trailing commas
            
            # FIX 3: Try to parse
            try:
                decision = json.loads(text)
                print(f" Parsed: {decision}")
                return decision
            except json.JSONDecodeError as e:
                print(f" JSON error: {e}")
                
                # FIX 4: Regex extraction as fallback
                action_match = re.search(r'"action":\s*"([^"]+)"', text)
                
                if action_match:
                    action = action_match.group(1)
                    
                    # Try to extract parameters
                    params = {}
                    param_match = re.search(r'"parameters":\s*\{([^}]+)\}', text)
                    if param_match:
                        param_str = param_match.group(1)
                        # Parse each parameter
                        for match in re.finditer(r'"([^"]+)":\s*"([^"]+)"', param_str):
                            params[match.group(1)] = match.group(2)
                    
                    fallback = {"action": action, "parameters": params}
                    print(f"🔧 Fallback parsing: {fallback}")
                    return fallback
        
        except Exception as e:
            print(f"❌ Tool selection failed: {e}")
        
        return {"action": "none", "error": "Parsing failed"}
    
    def _generate_plan_robust(self, planner, user_input, context):
        """Robust plan generation"""
        tool_menu = registry.get_tool_menu()
        
        prompt = f"""Create a step-by-step plan.

        TASK: {user_input}

        TOOLS:
        {tool_menu}

        Return JSON:
        {{
        "steps": [
            {{"action": "tool_name", "parameters": {{"key": "value"}}}},
            ...
        ]
        }}

        JSON:"""
        
        try:
            output = planner(prompt, max_tokens=400, temperature=0.2, stop=["\n\n\n"])
            text = output['choices'][0]['text'].strip()
            
            # Clean and extract JSON
            first_brace = text.find('{')
            last_brace = text.rfind('}')
            
            if first_brace != -1 and last_brace != -1:
                text = text[first_brace:last_brace+1]
            
            plan = json.loads(text)
            print(f"Plan generated with {len(plan.get('steps', []))} steps")
            return plan
            
        except Exception as e:
            print(f" Plan generation failed: {e}")
            return {"steps": []}
    
    async def _generate_task_completion(self, original_input, result, vad):
        """Generate completion message"""
        if result.get("success"):
            if "tool" in result:
                result_summary = f"{result['tool']}: {result.get('result', 'Done')[:100]}"
            else:
                result_summary = f"Completed {len(result.get('results', []))} steps"
        else:
            result_summary = f"Failed: {result.get('error', 'Unknown')}"
        
        prompt = f"""<|system|>
        You are Neuro-Jarvis. Task completed.

        TASK: {original_input}
        RESULT: {result_summary}

        Report what you found (2 sentences max, casual tone).

        <|assistant|>
        """
        
        return await self._generate_with_soul(prompt, max_tokens=80, temperature=0.7)
    
    def _should_interrupt(self):
        """Decide if should interrupt conversation"""
        # Check if user recently sent a message
        time_since_input = (datetime.now() - self.last_input_time).total_seconds()
        
        # If user just sent something, don't interrupt
        if time_since_input < 5:
            return False
        
        # If it's been a while (>15s), probably waiting
        if time_since_input > 15:
            return True
        
        # Default: don't interrupt
        return False
    
    def _update_topic(self, user_input, response):
        """Track conversation topic"""
        combined = (user_input + " " + response).lower()
        
        # Extract keywords
        words = [w for w in combined.split() if len(w) > 3]
        if not words:
            return
        
        # Use most common meaningful words as subject
        from collections import Counter
        common = Counter(words).most_common(3)
        subject = " ".join([w for w, _ in common[:2]])
        
        if not self.current_topic or self.current_topic.get('subject') != subject:
            self.current_topic = {
                'subject': subject,
                'started': datetime.now(),
                'depth': 0
            }
        else:
            self.current_topic['depth'] += 1
    
    async def _generate_with_soul(self, prompt, max_tokens=120, temperature=0.85, top_p=0.92, repitition_penalty=1.15):
        """Helper to generate with soul model"""
        try:
            res = self.manager.active_model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repeat_penalty=repitition_penalty,
                stop=["<|user|>", "<|system|>", "\n\n\n"]
            )
            
            response = res['choices'][0]['text'].strip()
            
            # Clean up artifacts
            response = re.sub(r'<\|.*?\|>', '', response)
            response = re.sub(r'\[.*?\]', '', response)  # Remove [PLANNER], etc
            
            if not response:
                return "..."
            
            return response
            
        except Exception as e:
            print(f"Generation error: {e}")
            return "Hmm, I'm having trouble responding right now."
    
    def _get_intent(self, classifier, user_input):
        """Classify intent"""
        prompt = f"""Classify: CHAT, SIMPLE_TASK, or COMPLEX_TASK

        Examples:
        "Hello" -> CHAT
        "What do you think?" -> CHAT
        "Search for X" -> SIMPLE_TASK
        "Debug and commit" -> COMPLEX_TASK

        Input: "{user_input}"

        Classification (one word):"""
        
        res = classifier(prompt, max_tokens=10, stop=["\n", "."], temperature=0.0)
        intent = res['choices'][0]['text'].strip().upper()
        
        if "SIMPLE" in intent:
            return "SIMPLE_TASK"
        elif "COMPLEX" in intent:
            return "COMPLEX_TASK"
        return "CHAT"
    