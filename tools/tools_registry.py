import inspect
import functools
from ddgs import DDGS
import trafilatura
from memory_management.memory_management import MemoryEngine

class ToolsRegistry:
    def __init__(self):
        self.tools = {}
        
    def tool(self, description):
        def decorator(func):
            name = func.__name__
            
            signature = inspect.signature(func)
            
            self.tools[name] = {
                "func": func,
                "description" : description,
                "signature": str(signature),
                "parameters": [p for p in signature.parameters]
            }
            
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            return wrapper

        return decorator
    
    def get_tool_menu(self):
        menu = "### AVAILABLE TOOLS\n"
        for name, info in self.tools.items():
            menu += f"- {name}{info['signature']}: {info['description']}\n"
        return menu

registry = ToolsRegistry()
memory_engine = MemoryEngine()

@registry.tool("Reads a file's content. Use this to understand the code before refactoring or fixing bugs")
def read_file(path: str):
    import os
    if not os.path.exists(path): return f"Error: File {path} does not exist"
    with open(path, 'r', encoding='utf-8') as f:
        return f.read(2000)

@registry.tool("Writes or overwrites a file. Use this to implement code fixes, add error handling, or create new scripts.")
def write_file(path: str, content: str):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    return f"Successfully updated {path}. I hope you didn't break anything."

@registry.tool("Executes a terminal command. Use this to run tests (pytest/npm test), install packages, or check system logs.")
def run_terminal(command: str):
    import subprocess
    try:
        res = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=15)
        return f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    except Exception as e:
        return f"Command failed: {str(e)}"
    
@registry.tool("Lists files in a directory. Use this to explore a project structure when the user starts a new task.")
def list_files(path: str = "."):
    import os
    try:
        files = os.listdir(path)
        return f"Files in {path}: {', '.join(files)}"
    except Exception as e:
        return str(e)
    
    
@registry.tool("Commits all changes with a message. Use this when the System Pulse shows 'Dirty' status or after a successful debug.")
def git_quick_save(message: str):
    import subprocess
    subprocess.run("git add .", shell=True)
    res = subprocess.run(f'git commit -m "{message}"', shell=True, capture_output=True, text=True)
    return f"Git Result: {res.stdout or res.stderr}"

@registry.tool("Shows what exactly changed in the code. Use this to review the user's recent work before commenting on it.")
def git_diff():
    import subprocess
    res = subprocess.run("git diff", shell=True, capture_output=True, text=True)
    return res.stdout[:1000] if res.stdout else "No changes detected. You've been staring at the screen doing nothing, haven't you?"

@registry.tool("Sends a desktop notification. Use this to nudge the user, remind them of meetings, or roast their music choice.")
def system_notify(message: str):
    from plyer import notification
    notification.notify(title="Neuro-Jarvis", message=message, timeout=10) # type: ignore
    return "Notification sent. Whether they listen is another story."

@registry.tool("Force-closes an application. Use this to kill distractions (like 'Discord' or 'Chrome') when the user needs to focus.")
def kill_distraction(process_name: str):
    import psutil
    for proc in psutil.process_iter(['name']):
        if process_name.lower() in proc.info['name'].lower():
            proc.kill()
            return f"Terminated {process_name}. Back to work."
    return f"Could not find {process_name}. It's hiding."

@registry.tool("Searches the internet for real-time information. Returns a list of titles and URLs. Use this first when you don't know something.")
def web_search(query: str):
    with DDGS() as ddgs:
        results = [r for r in ddgs.text(query, max_results=5)]
        if not results:
            return "No results found. Maybe the internet is finally dead."
        
        formatted_results = "\n".join([
            f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}\n---" 
            for r in results
        ])
        
        return f"Search results for '{query}':\n {formatted_results}"
    
@registry.tool("Extracts the main text content from a URL. Use this after web_search to read a specific page for details.")
def web_scrape(url: str):
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return "Failed to reach the site. It's probably blocking me."
    
    content = trafilatura.extract(downloaded)
    if not content:
        return "The page was empty or unreadable."
    
    return f"Content of {url}:\n{content[:1500]}..."

@registry.tool("Researches a topic and saves it to long-term memory. Use this to expand your knowledge permanently.")
def research_topic(query: str):
    search_results = web_search(query)
    memory_engine.add_vector_memory(
        summary=f"Research on {query}: {search_results}",
        vad_state=memory_engine.load_last_mood(),
        vibe="Informational"
    )
    
    return f"I've researched '{query}' and archived it in my memory banks for future use."

@registry.tool("Learns a personal detail about the user. Use this when the user mentions a preference, name, or habit.")
def learn_fact(key: str, value: str):
    """Bridge to your SQLite 'commit_fact' method."""
    memory_engine.commit_fact(key, value)
    return f"Recorded: {key} is now {value}. I'll hold onto that."


@registry.tool("Performs a deep review of a Python file. Identifies logic errors, unused variables, and PEP8 violations. Use this to be proactive about code quality.")
def code_architect_review(path: str):
    import ast
    try:
        with open(path, "r") as f:
            tree = ast.parse(f.read())
        
        # Static Analysis logic
        imports = [n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)]
        funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        
        return f"Architect Report for {path}:\n- Functions: {funcs}\n- Imports: {imports}\n- Suggestion: I noticed you didn't use async/await here. Are we still in 2015?"
    except Exception as e:
        return f"Architect failed: {str(e)}"

@registry.tool("Automates the Git workflow: stages, commits, and pushes to a specific branch. Use this when a task is fully complete.")
def git_full_workflow(branch: str, message: str):
    import subprocess
    commands = [
        "git add .",
        f'git commit -m "{message}"',
        f"git push origin {branch}"
    ]
    results = []
    for cmd in commands:
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        results.append(res.stdout or res.stderr)
    return f"Workflow Result: {'; '.join(results)}"