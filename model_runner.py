import os
import re
import time
import numpy as np
import json
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
from llama_cpp import Llama, LlamaGrammar
from kokoro_onnx import Kokoro
import queue
import threading

from tools import handle_tools
import memory_management as mem
import short_term_memory as stm
from system_awareness import SystemAwareness
from action_executor import ActionExecutor

from personality.brain_affective import BrainAffective
from colorama import Fore, Style

MODEL_PATH = "D:/AI_Training/jarvis-q4_k_m.gguf"
EXECUTOR_MODEL_PATH = "D:/AI_Training/jarvis-executor-q4_k_m.gguf"
KOKORO_MODEL = "kokoro-v1.0.onnx" 
KOKORO_VOICES = "voices-v1.0.bin"

VAD_THRESHOLD = 0.5      
SAMPLE_RATE = 16000
BLOCK_SIZE = 512
SPEECH_PAUSE = 0.8
HALLUCINATIONS = {"and", "and and", "you", "so", "thanks", "thank you", "."}

print(">> INITIALIZING JARVIS 2.0 (HARDENED)...")

try:
    print(Fore.YELLOW + ">> Loading Ears (Whisper Small on GPU)...")
    stt_model = WhisperModel("small.en", device="cpu", compute_type="float16")
except Exception:
    print(Fore.RED + "!! GPU STT Failed, falling back to CPU...")
    stt_model = WhisperModel("base.en", device="cpu", compute_type="int8")
    
vad_model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', force_reload=False)
(get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils

llm = Llama(
    model_path=MODEL_PATH,
    n_gpu_layers=-1, 
    n_ctx=2048, 
    verbose=False
)

tts = Kokoro(KOKORO_MODEL, KOKORO_VOICES)

executor_llm = Llama(
    model_path=EXECUTOR_MODEL_PATH,
    n_gpu_layers=-1,
    n_ctx=512,  
    verbose=False
)

print(">> SYSTEM ONLINE.")


if not mem.is_initialized():
    print("Long-term memory not initialized!")
    print("Run: python long_term_memory.py")
    print("(Continuing anyway, but file search may be limited)")
else:
    stats = mem.get_file_stats()
    print(f"Long-term memory: {stats['total_files']} files indexed")

short_term = stm.ShortTermMemory(max_conversation_turns=10, max_context_events=20)

system_awareness = SystemAwareness()
action_executor = ActionExecutor(safety_enabled=True)

brain = BrainAffective(
    soul_llm=llm,
    executor_llm=executor_llm,
    action_executor=action_executor,
    enable_autonomous=True 
)

print(Fore.GREEN + " Affective Brain initialized!")

audio_queue = queue.Queue()

ai_is_speaking = False 

def sync_system_to_memory():
    seen_timestamps = set()
    while True:
        time.sleep(2)
        try:
            activities = system_awareness.get_activity_log(count=10)
            for activity in activities:
                timestamp = activity.get('timestamp')
                if timestamp in seen_timestamps:
                    continue
                seen_timestamps.add(timestamp)
                event_type = activity.get('type')
                
                if event_type == 'window_change':
                    window_title = activity.get('data', '')
                        
                    short_term.add_system_event(
                            'window_change',
                            window_title,
                            activity
                    )
                    print(f"Window: {window_title}")
                    
                elif event_type == 'file_event':
                    filename = activity.get('filename', 'unknown')
                    event_action = activity.get('event_type', 'modified')
                    short_term.add_system_event(
                        'file_event',
                        filename,
                        {'event_type': event_action, 'filename': filename}
                    )
                    print(f"File {event_action}: {filename}")
                elif event_type in ['app_started', 'app_closed']:
                    app_name = activity.get('data', '')
                    short_term.add_system_event(
                        event_type,
                        app_name,
                        activity
                    )
            
            if len(seen_timestamps) > 50:
                seen_timestamps = set(list(seen_timestamps)[-50:])
                
        except Exception as e:
            print(f" Sync error: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(1)

def clean_text_for_speaker(text):
    """Removes HTML, Tags, and Emojis so the voice doesn't choke."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = text.replace('*', '').replace('_', '')
    return text.strip()    
        
def mic_callback(indata, frames, time, status):
    if not ai_is_speaking: 
        audio_queue.put(indata.copy())

def process_audio():
    global ai_is_speaking
    buffer = []
    silence_counter = 0
    speaking_started = False
    
    print(">> LISTENING...")
    
    while True:
        if ai_is_speaking:
            while not audio_queue.empty():
                audio_queue.get()
            time.sleep(0.1)
            continue
            
        chunk = audio_queue.get()
        audio_tensor = torch.from_numpy(chunk.flatten()).float()

        speech_prob = vad_model(audio_tensor, SAMPLE_RATE).item()
        
        if speech_prob > VAD_THRESHOLD:
            speaking_started = True
            silence_counter = 0
            buffer.append(chunk)
        elif speaking_started:
            buffer.append(chunk)
            silence_counter += 1
            
            if silence_counter > (SAMPLE_RATE / BLOCK_SIZE * SPEECH_PAUSE): 
                print(".", end="", flush=True)
                
                full_audio = np.concatenate(buffer).flatten()
                
                segments, _ = stt_model.transcribe(
                    full_audio, 
                    beam_size=1, 
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6
                )
                
                user_text = " ".join([s.text for s in segments]).strip()
                
                clean_check = re.sub(r'[^\w\s]', '', user_text.lower()).strip()
                if clean_check in HALLUCINATIONS or len(clean_check) < 2:
                    buffer = []
                    speaking_started = False
                    continue

                print(f"\nUSER: {user_text}")
                
                ai_is_speaking = True
                generate_response(user_text)
                ai_is_speaking = False
                
                print(">> LISTENING...")
                buffer = []
                speaking_started = False

def play_audio_chunk(text):
    clean_text = re.sub(r"\[.*?\]", "", text).strip()
    if not clean_text: return
    
    try:
        samples, sample_rate = tts.create(clean_text, voice='af_bella', speed=1.1)
        sd.play(samples, sample_rate)
        sd.wait() 
    except Exception as e:
        print(f"[TTS Error: {e}]")

def generate_response(prompt):
    
    short_term.add_conversation("user", prompt)
    
    context_str = short_term.get_full_context_for_llm()
    
    external_context = {
        'system_context': context_str, 
    }
    
    try:
        response = brain.process_input(prompt, external_context=external_context)
        
        short_term.add_conversation("assistant", response)
        
        print(f"{Fore.CYAN}JARVIS: {response}{Style.RESET_ALL}")
        play_audio_chunk(response)
        
    except Exception as e:
        print(f"{Fore.RED}ERROR: {e}{Style.RESET_ALL}")
        import traceback
        traceback.print_exc()
        
        error_msg = "Sorry, I had trouble processing that."
        play_audio_chunk(error_msg)
        short_term.add_conversation("assistant", error_msg)
    
        
if __name__ == "__main__":
    system_awareness.start()
    threading.Thread(target=process_audio, daemon=True).start()
    threading.Thread(target=sync_system_to_memory, daemon=True).start()
    
    with sd.InputStream(callback=mic_callback, channels=1, samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE):
        print(">> LISTENING... (Ctrl+C to Stop)")
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n>> Shutting down system awareness...")
            system_awareness.stop()
            if brain.autonomous_pulse:
                print(">> Stopping autonomous pulse...")
                brain.autonomous_pulse.stop()
            
            print(">> JARVIS OFFLINE.")