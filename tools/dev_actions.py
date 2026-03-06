import subprocess
import os

class DevActions:
    def git_commit(self, message):
        try:
            subprocess.run(["git", "add", "."], check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", message], check=True, capture_output=True)
            return f"Git changes committed with message: {message}"
        except Exception as e:
            return f"Git failed: {str(e)}"
        
    def run_command(self, command):
        try:
            result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=10)
            return f"STDOUT: {result.stdout[:200]} | STDERR: {result.stderr[:200]}"
        except Exception as e:
            return f"Command failed: {str(e)}"

    def read_file(self, path):
        if not os.path.exists(path): return "Error: File not found."
        with open(path, 'r', encoding='utf-8') as f:
            return f.read(1000)
        
    