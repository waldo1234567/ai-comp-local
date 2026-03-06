import spotipy
from spotipy.oauth2 import SpotifyOAuth

class MediaActions:
    def __init__(self):
        scope = "user-modify-playback-state user-read-playback-state"
        try:
            self.sp = spotipy.Spotify(auth_manager=SpotifyOAuth(scope=scope))
        except:
            self.sp = None
            
    def play(self, uri=None):
        if not self.sp: return "Spotify not configured."
        self.sp.start_playback(uris=[uri] if uri else None)
        return "Music started."
    
    def pause(self):
        self.sp.pause_playback() # type: ignore
        return "Music paused."
    
    def skip(self):
        self.sp.next_track() # type: ignore
        return "Skipped to next track."
    
    
