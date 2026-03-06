import webbrowser

class WebActions:
    def search(self, query):
        url = f"https://www.google.com/search?q={query}"
        webbrowser.open(url)
        return f"Opened browser search for: {query}"
    
    def add_event(self, summary, start_time):
        return f"Added event '{summary}' to calendar at {start_time}."