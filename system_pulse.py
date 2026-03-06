import psutil
import datetime
import pygetwindow as gw
import pynvml
import os

class SystemPulse:
    def __init__(self):
        try:
            pynvml.nvmlInit()
            self.gpu_available = True
        except Exception as e:
            print(f"Error initializing pynvml. MESSAGE: {e}")
            self.gpu_available = False
    
    def get_active_window(self):
        try:
            window = gw.getActiveWindow()
            return window.title if window else "Desktop"
        except Exception as e:
            print(f"Error getting window: {e}")
            return "Unknown"
    
    def get_system_stats(self):
        stats = {
            "cpu_usage": f"{psutil.cpu_percent()}%",
            "ram_usage": f"{psutil.virtual_memory().percent}%",
        }
        
        if self.gpu_available:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            
            stats["gpu_load"] = f"{pynvml.nvmlDeviceGetUtilizationRates(handle).gpu}%"
            stats["gpu_vram"] = f"{round(info.used / 1024**2)}MB / {round(info.total / 1024**2)}MB"
            stats["gpu_temp"] = f"{temp}C"
        
        return stats
    
    
    def get_time_context(self):
        now = datetime.datetime.now()
        
        return {
            "time": now.strftime("%H:%M"),
            "date": now.strftime("%Y-%m-%d"),
            "day": now.strftime("%A"),
            "is_late": now.hour > 23 or now.hour < 5
        }
        
    def get_file_activity(self, watch_path):
        try:
            files = os.listdir(watch_path)
            return {"file_count": len(files), "path": watch_path}
        except:
            return "Path not found"
        
    def full_pulse(self):
        stats = self.get_system_stats()
        time_info = self.get_time_context()
        
        return {
            "timestamp": time_info["time"],
            "date_context": f"{time_info['day']}, {time_info['date']}",
            "active_app": self.get_active_window(),
            "hardware": stats,
            "proactive_triggers": {
                "is_overloaded": psutil.cpu_percent() > 85,
                "is_late_night": time_info["is_late"]
            }
        }
        
if __name__ == "__main__":
    pulse = SystemPulse()
    print(pulse.full_pulse())