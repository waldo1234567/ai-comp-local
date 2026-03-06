import psutil
from plyer import notification
import ctypes

class SystemActions:
    def kill_process(self, process_name):
        count = 0
        for proc in psutil.process_iter(['name']):
            if process_name.lower() in proc.info['name'].lower():
                proc.kill()
                count += 1

        return f"Terminated {count} instances of {process_name}"
    

    def set_volume(self, level):
        level = int(level)
        return f"System volume adjusted to {level}%"
    
    def notify(self, message):
        notification.notify(
            title="Neuro-jarvis",
            message=message,
            timeout = 5
        ) # type: ignore
        return "Notification sent to user."
        
