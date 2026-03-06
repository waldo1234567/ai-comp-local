import asyncio
import queue
import threading
import numpy as np
import sounddevice as sd
from kokoro_onnx import Kokoro
from faster_whisper import WhisperModel
import torch
from llama_cpp import Llama
import time
from collections import deque


MODEL_PATH =  "D:/AI_Training/neuro_jarvis-q4_k_m.gguf"
WHISPER_MODEL = "tiny.en"
KOKORO_MODEL = "kokoro-v1.0.onnx"
KOKORO_VOICES = "voices-v1.0.bin"

input_queue = queue.Queue()
tts_text_queue = queue.Queue()
audio_playback_queue = queue.Queue()

class NeuroJarvis:
    def __init__(self):
        print(">> Initializing Neuro-Jarvis Systems...")
        
        self.ai_is_speaking = False
        self.stop_signal = threading.Event() # Used to kill TTS instantly
        self.audio_lock = threading.Lock()
        self.stt = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        self.tts = Kokoro(KOKORO_MODEL, KOKORO_VOICES)
        self.combined_voice = (
            self.tts.voices["af_sky"] * 0.4 + 
            self.tts.voices["af_bella"] * 0.4 + 
            self.tts.voices["af_sarah"] * 0.2
        )
        self.vad_model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', onnx=True)
        self.model = Llama(
            model_path=MODEL_PATH,
            n_gpu_layers=-1,
            n_ctx=512,
            verbose=False,
            flash_attn=True
        )

        threading.Thread(target=self.synthesizer_worker, daemon=True).start()
        threading.Thread(target=self.speaker_worker, daemon=True).start()
        threading.Thread(target=self.listen_loop, daemon=True).start()

        asyncio.run(self.main_loop())

    # --- WORKER 1: TTS GENERATION ---
    def synthesizer_worker(self):
        while True:
            text = tts_text_queue.get()
            if text is None: break
            
            # Check if we should abort generation (user interrupted)
            if self.stop_signal.is_set():
                tts_text_queue.task_done()
                continue
                
            try:
                samples, sr = self.tts.create(text, voice=self.combined_voice, speed=1.15)
                trim_threshold = int(sr * 0.15) 
                if len(samples) > trim_threshold:
                    samples = samples[:-trim_threshold]

                audio_playback_queue.put((samples, sr))
            except Exception as e:
                print(f"Synthesizer Error: {e}")
            tts_text_queue.task_done()

    # --- WORKER 2: SPEAKER (With Instant Kill Switch) ---
    def speaker_worker(self):
        while True:
            audio_data = audio_playback_queue.get()
            if audio_data is None: break
            
            with self.audio_lock: # Ensure exclusive access to the sound card
                if self.stop_signal.is_set():
                    audio_playback_queue.task_done()
                    continue

                samples, samplerate = audio_data
                self.ai_is_speaking = True 
                try:
                    sd.play(samples, samplerate=samplerate, blocksize=2048)
                    duration = (len(samples) / samplerate) - 0.1
                    start_time = time.time()
                    while time.time() - start_time < duration:
                        if self.stop_signal.is_set():
                            sd.stop()
                            break
                        time.sleep(0.005)
                except Exception: pass
                if audio_playback_queue.empty():
                    self.ai_is_speaking = False
            audio_playback_queue.task_done()

    # --- WORKER 3: LISTENING (Barge-In Logic) ---
    def listen_loop(self):
        chunk_size = 512
        audio_buffer = []
        pre_roll = deque(maxlen=20) 
        is_speaking = False
        silence_threshold = 0
        
        # BARGE-IN THRESHOLDS
        # Standard: 0.05 energy
        # Interrupt: 0.20 energy (You must speak louder than her to interrupt)
        BASE_ENERGY_THRESHOLD = 0.05
        INTERRUPT_ENERGY_THRESHOLD = 0.20 
        
        def callback(indata, frames, time, status):
            nonlocal is_speaking, audio_buffer, silence_threshold
            
            audio_float32 = indata.flatten().astype(np.float32)
            energy = np.linalg.norm(audio_float32)
            
            # Dynamic Sensitivity
            current_energy_thresh = INTERRUPT_ENERGY_THRESHOLD if self.ai_is_speaking else BASE_ENERGY_THRESHOLD
            
            with torch.no_grad():
                audio_tensor = torch.from_numpy(audio_float32)
                speech_prob = self.vad_model(audio_tensor, 16000).item()
            
            # LOGIC: VAD says "Speech" AND Energy is high enough
            if speech_prob > 0.6 and energy > current_energy_thresh:
                if not is_speaking:
                    is_speaking = True
                    print("\n[!] Interruption Detected!")
                    
                    self.stop_signal.set()
                    
                    sd.stop()

                    while not audio_playback_queue.empty():
                        try: audio_playback_queue.get_nowait()
                        except: break
                    while not tts_text_queue.empty():
                        try: tts_text_queue.get_nowait()
                        except: break
                    
                    audio_buffer.extend(list(pre_roll))
                
                audio_buffer.append(audio_float32)
                silence_threshold = 0
                
            elif is_speaking:
                audio_buffer.append(audio_float32)
                silence_threshold += 1
                if silence_threshold > 15:
                    input_queue.put(np.concatenate(audio_buffer))
                    audio_buffer = []
                    is_speaking = False
                    self.stop_signal.clear() # Reset interrupt flag
            else:
                pre_roll.append(audio_float32)

        with sd.InputStream(samplerate=16000, channels=1, callback=callback, blocksize=chunk_size):
            print(">> Neuro is listening... (Interrupts Enabled)")
            while True: time.sleep(0.5)

    async def main_loop(self):
        while True:
            if not input_queue.empty():
                audio_data = input_queue.get()
                
                # Check for self-interruption (Echo filtering)
                # If she was speaking and the audio clip is very short/quiet, it might be an echo
                if self.ai_is_speaking and len(audio_data) < 16000:
                    # Optional: Add logic here to ignore echoes
                    pass 

                segments, _ = self.stt.transcribe(audio_data, beam_size=1, vad_filter=True)
                user_text = "".join([s.text for s in segments]).strip()
                
                if len(user_text) < 2: continue
                print(f"\nYou: {user_text}")
                
                # Double check to ensure we stop any lingering audio
                self.stop_signal.set()
                await asyncio.sleep(0.1) 
                self.stop_signal.clear()

                await self.generate_and_play(user_text)
            
            await asyncio.sleep(0.02)

    async def generate_and_play(self, text, vad_text):
        prompt = f"### Instruction:\n[{vad_text}\n\n### Input:\n{text}\n\n### Response:\n"
        stream = self.model(prompt, max_tokens=150, stop=["###", "<|endoftext|>"], temperature=0.8, stream=True)
        
        sentence_buffer = ""    
        last_flush_time = time.time()
        print("Neuro: ", end="", flush=True)
        
        for output in stream:
            # If user interrupted mid-generation, stop generating
            if self.stop_signal.is_set():
                print(" [Interrupted]")
                break
            
            await asyncio.sleep(0.001)
            
            token = output['choices'][0]['text']
            print(token, end="", flush=True)
            sentence_buffer += token
            
            now = time.time()
            if any(p in token for p in [".", "!", "?", "\n"]) or ("," in token and len(sentence_buffer) > 25):
                clean = sentence_buffer.strip()
                if clean:
                    tts_text_queue.put(clean)
                    sentence_buffer = ""
                    last_flush_time = now
            
            await asyncio.sleep(0.01) 

        if sentence_buffer.strip() and not self.stop_signal.is_set():
            tts_text_queue.put(sentence_buffer.strip())

if __name__ == "__main__":
    NeuroJarvis()
        
    
        
        
                
                
