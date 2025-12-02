"""
Voice AI Assistant - Client Script
===================================
This client captures audio from the microphone, sends it to the server,
and plays back the AI response audio using local TTS.

Features:
---------
- Real-time microphone capture using PyAudio
- Voice activity detection (silence detection)
- WebSocket communication with the server
- Live transcription display
- Local TTS audio playback using pyttsx3
- Error handling and reconnection logic

Usage:
------
    python client.py [--server-url ws://localhost:5000/ws/voice]
    
    Controls:
    - Press Enter to start recording
    - Speak your message
    - Recording stops automatically after silence
    - Type 'quit' or 'exit' to close
    - Type 'reset' to start a new conversation

Data Flow:
----------
1. User speaks into microphone
2. Audio captured and sent to server via WebSocket
3. Server transcribes audio, sends to LLM, returns response
4. Client speaks the response using local TTS engine
"""

import sys
import json
import time
import wave
import base64
import asyncio
import argparse
import threading
from typing import Optional
from collections import deque

try:
    import pyaudio
except ImportError:
    print("Error: PyAudio not installed. Please install it with: pip install pyaudio")
    sys.exit(1)

try:
    import websockets
except ImportError:
    print("Error: websockets not installed. Please install it with: pip install websockets")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("Error: numpy not installed. Please install it with: pip install numpy")
    sys.exit(1)

try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    print("Warning: pyttsx3 not installed. TTS will be disabled.")
    TTS_AVAILABLE = False


CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000

SILENCE_THRESHOLD = 500
SILENCE_DURATION = 1.5
MIN_RECORDING_DURATION = 0.5

DEFAULT_SERVER_URL = "ws://localhost:5000/ws/voice"


class LocalTTSEngine:
    """Local Text-to-Speech engine using pyttsx3."""
    
    def __init__(self):
        self.engine = None
        self._initialized = False
        self._lock = threading.Lock()
        self._init_engine()
    
    def _init_engine(self):
        """Initialize the TTS engine."""
        if not TTS_AVAILABLE:
            return
        try:
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)
            self.engine.setProperty('volume', 0.9)
            voices = self.engine.getProperty('voices')
            if voices:
                self.engine.setProperty('voice', voices[0].id)
            self._initialized = True
            print("   TTS Engine: Initialized")
        except Exception as e:
            print(f"   TTS Engine: Failed to initialize ({e})")
            self._initialized = False
    
    def speak(self, text: str):
        """
        Speak the given text.
        
        Args:
            text: Text to speak
        """
        if not self._initialized or not self.engine:
            return
        
        with self._lock:
            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception as e:
                print(f"TTS error: {e}")
    
    def speak_async(self, text: str):
        """
        Speak the given text in a background thread.
        
        Args:
            text: Text to speak
        """
        if not self._initialized:
            return
        thread = threading.Thread(target=self.speak, args=(text,), daemon=True)
        thread.start()


class AudioRecorder:
    """Handles microphone audio capture with voice activity detection."""
    
    def __init__(
        self,
        chunk_size: int = CHUNK,
        sample_format: int = FORMAT,
        channels: int = CHANNELS,
        rate: int = RATE,
        silence_threshold: float = SILENCE_THRESHOLD,
        silence_duration: float = SILENCE_DURATION
    ):
        self.chunk_size = chunk_size
        self.sample_format = sample_format
        self.channels = channels
        self.rate = rate
        self.silence_threshold = silence_threshold
        self.silence_duration = silence_duration
        
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.is_recording = False
        self.audio_buffer = []
    
    def _get_audio_level(self, data: bytes) -> float:
        """Calculate the RMS audio level from audio data."""
        audio_array = np.frombuffer(data, dtype=np.int16)
        return np.sqrt(np.mean(audio_array.astype(np.float64) ** 2))
    
    def calibrate_silence_threshold(self, duration: float = 2.0) -> float:
        """
        Calibrate the silence threshold based on ambient noise.
        
        Args:
            duration: How long to sample ambient noise (seconds)
            
        Returns:
            Calculated threshold value
        """
        print(f"Calibrating microphone... Please stay quiet for {duration} seconds.")
        
        stream = self.audio.open(
            format=self.sample_format,
            channels=self.channels,
            rate=self.rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        
        levels = []
        num_chunks = int(self.rate / self.chunk_size * duration)
        
        for _ in range(num_chunks):
            data = stream.read(self.chunk_size, exception_on_overflow=False)
            levels.append(self._get_audio_level(data))
        
        stream.stop_stream()
        stream.close()
        
        avg_level = np.mean(levels)
        std_level = np.std(levels)
        threshold = avg_level + 2 * std_level + 100
        
        self.silence_threshold = max(threshold, 300)
        print(f"Calibration complete. Silence threshold set to: {self.silence_threshold:.0f}")
        
        return self.silence_threshold
    
    def record_until_silence(self, show_levels: bool = True) -> Optional[bytes]:
        """
        Record audio from the microphone until silence is detected.
        
        Args:
            show_levels: Whether to display audio levels during recording
            
        Returns:
            Recorded audio as bytes, or None if recording failed
        """
        self.stream = self.audio.open(
            format=self.sample_format,
            channels=self.channels,
            rate=self.rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        
        self.is_recording = True
        self.audio_buffer = []
        
        silence_start = None
        recording_start = time.time()
        has_speech = False
        
        print("\n🎤 Recording... (speak now, will stop after silence)")
        
        try:
            while self.is_recording:
                data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                self.audio_buffer.append(data)
                
                level = self._get_audio_level(data)
                
                if show_levels:
                    bar_length = int(min(level / 100, 50))
                    bar = "█" * bar_length + "░" * (50 - bar_length)
                    status = "🔊" if level > self.silence_threshold else "🔇"
                    print(f"\r{status} [{bar}] {level:.0f}  ", end="", flush=True)
                
                if level > self.silence_threshold:
                    has_speech = True
                    silence_start = None
                else:
                    if silence_start is None:
                        silence_start = time.time()
                    elif time.time() - silence_start > self.silence_duration:
                        if has_speech and (time.time() - recording_start) > MIN_RECORDING_DURATION:
                            break
                
                if time.time() - recording_start > 30:
                    print("\n⚠️  Maximum recording duration reached (30 seconds)")
                    break
                    
        except Exception as e:
            print(f"\n❌ Recording error: {e}")
            return None
        finally:
            self.is_recording = False
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
        
        if not has_speech:
            print("\n⚠️  No speech detected")
            return None
        
        print(f"\n✅ Recording complete ({time.time() - recording_start:.1f} seconds)")
        
        return b''.join(self.audio_buffer)
    
    def stop_recording(self):
        """Stop the current recording."""
        self.is_recording = False
    
    def cleanup(self):
        """Clean up audio resources."""
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.audio.terminate()


class VoiceAssistantClient:
    """WebSocket client for the Voice AI Assistant."""
    
    def __init__(self, server_url: str = DEFAULT_SERVER_URL, enable_tts: bool = True):
        self.server_url = server_url
        self.websocket = None
        self.is_connected = False
        self.recorder = AudioRecorder()
        self.tts = LocalTTSEngine() if enable_tts and TTS_AVAILABLE else None
        self.enable_tts = enable_tts and TTS_AVAILABLE
        self.running = True
        self.reconnect_delay = 1
        self.max_reconnect_delay = 30
    
    async def connect(self) -> bool:
        """
        Connect to the server WebSocket.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            self.websocket = await websockets.connect(
                self.server_url,
                ping_interval=20,
                ping_timeout=10
            )
            self.is_connected = True
            self.reconnect_delay = 1
            print(f"✅ Connected to server: {self.server_url}")
            
            response = await self.websocket.recv()
            data = json.loads(response)
            if data.get("type") == "connected":
                dify_status = "✅" if data.get("dify_configured") else "⚠️  Not configured"
                print(f"   Dify API: {dify_status}")
            
            return True
            
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            self.is_connected = False
            return False
    
    async def reconnect(self):
        """Attempt to reconnect with exponential backoff."""
        while self.running and not self.is_connected:
            print(f"🔄 Reconnecting in {self.reconnect_delay} seconds...")
            await asyncio.sleep(self.reconnect_delay)
            
            if await self.connect():
                return True
            
            self.reconnect_delay = min(self.reconnect_delay * 2, self.max_reconnect_delay)
        
        return False
    
    async def send_audio(self, audio_data: bytes):
        """
        Send audio data to the server.
        
        Args:
            audio_data: Raw audio bytes to send
        """
        if not self.is_connected or not self.websocket:
            print("❌ Not connected to server")
            return
        
        try:
            chunk_size = 8192
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i + chunk_size]
                encoded = base64.b64encode(chunk).decode('utf-8')
                
                await self.websocket.send(json.dumps({
                    "type": "audio",
                    "data": encoded
                }))
            
            await self.websocket.send(json.dumps({
                "type": "end_audio",
                "enable_tts": False
            }))
            print("📤 Audio sent to server")
            
        except Exception as e:
            print(f"❌ Failed to send audio: {e}")
            self.is_connected = False
    
    async def send_text(self, text: str):
        """
        Send text directly to the server (bypassing speech recognition).
        
        Args:
            text: Text message to send
        """
        if not self.is_connected or not self.websocket:
            print("❌ Not connected to server")
            return
        
        try:
            await self.websocket.send(json.dumps({
                "type": "text",
                "data": text,
                "enable_tts": False
            }))
            print(f"📤 Text sent: {text}")
            
        except Exception as e:
            print(f"❌ Failed to send text: {e}")
            self.is_connected = False
    
    async def send_reset(self):
        """Reset the conversation on the server."""
        if not self.is_connected or not self.websocket:
            return
        
        try:
            await self.websocket.send(json.dumps({"type": "reset"}))
        except:
            pass
    
    async def receive_responses(self):
        """Listen for and handle responses from the server."""
        while self.running and self.is_connected:
            try:
                response = await asyncio.wait_for(
                    self.websocket.recv(),
                    timeout=60
                )
                data = json.loads(response)
                
                msg_type = data.get("type", "")
                
                if msg_type == "processing":
                    print(f"⏳ {data.get('message', 'Processing...')}")
                    
                elif msg_type == "transcription":
                    print(f"\n📝 You said: \"{data.get('text', '')}\"")
                    
                elif msg_type == "response":
                    response_text = data.get("text", "")
                    success = data.get("success", True)
                    
                    if success:
                        print(f"\n🤖 Assistant: {response_text}")
                        if self.enable_tts and self.tts:
                            print("🔊 Speaking response...")
                            await asyncio.get_event_loop().run_in_executor(
                                None, self.tts.speak, response_text
                            )
                    else:
                        print(f"\n⚠️  Assistant: {response_text}")
                    
                    print("\n" + "=" * 50)
                    
                elif msg_type == "error":
                    print(f"\n❌ Error: {data.get('message', 'Unknown error')}")
                    
                elif msg_type == "reset":
                    print("🔄 Conversation reset")
                    
                elif msg_type == "audio_received":
                    pass
                    
                elif msg_type == "audio_response":
                    pass
                    
                elif msg_type == "pong":
                    pass
                    
            except asyncio.TimeoutError:
                if self.is_connected and self.websocket:
                    try:
                        await self.websocket.send(json.dumps({"type": "ping"}))
                    except:
                        self.is_connected = False
                        break
            except websockets.exceptions.ConnectionClosed:
                print("⚠️  Connection closed")
                self.is_connected = False
                break
            except Exception as e:
                print(f"❌ Receive error: {e}")
                break
    
    async def run_interactive(self):
        """Run the interactive voice assistant loop."""
        print("\n" + "=" * 50)
        print("     Voice AI Assistant - Interactive Client")
        print("=" * 50)
        print("\nCommands:")
        print("  [Enter]  - Start voice recording")
        print("  text     - Type a message instead of speaking")
        print("  reset    - Start a new conversation")
        print("  quit     - Exit the program")
        print("=" * 50)
        
        if not await self.connect():
            if not await self.reconnect():
                print("Failed to connect to server. Please ensure the server is running.")
                return
        
        self.recorder.calibrate_silence_threshold()
        
        receive_task = asyncio.create_task(self.receive_responses())
        
        try:
            while self.running:
                print("\n[Press Enter to speak, 'text' to type, 'quit' to exit]")
                
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None, input, "> "
                )
                user_input = user_input.strip().lower()
                
                if user_input in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    self.running = False
                    break
                    
                elif user_input == 'reset':
                    await self.send_reset()
                    
                elif user_input == 'text':
                    text_input = await asyncio.get_event_loop().run_in_executor(
                        None, input, "Enter your message: "
                    )
                    if text_input.strip():
                        await self.send_text(text_input.strip())
                        await asyncio.sleep(0.5)
                        
                elif user_input == '' or user_input == 'record':
                    if not self.is_connected:
                        print("⚠️  Not connected. Attempting to reconnect...")
                        if not await self.reconnect():
                            continue
                    
                    audio_data = await asyncio.get_event_loop().run_in_executor(
                        None, self.recorder.record_until_silence
                    )
                    
                    if audio_data:
                        await self.send_audio(audio_data)
                        await asyncio.sleep(0.5)
                else:
                    print(f"Unknown command: {user_input}")
                    
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
        finally:
            self.running = False
            receive_task.cancel()
            try:
                await receive_task
            except asyncio.CancelledError:
                pass
            self.recorder.cleanup()
            if self.websocket:
                await self.websocket.close()


def main():
    """Main entry point for the client."""
    parser = argparse.ArgumentParser(description="Voice AI Assistant Client")
    parser.add_argument(
        "--server-url",
        default=DEFAULT_SERVER_URL,
        help=f"WebSocket server URL (default: {DEFAULT_SERVER_URL})"
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable text-to-speech output"
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run microphone calibration only"
    )
    
    args = parser.parse_args()
    
    print("\n🎙️  Voice AI Assistant Client")
    print(f"📡 Server: {args.server_url}")
    print(f"🔊 TTS: {'Disabled' if args.no_tts else 'Enabled'}\n")
    
    client = VoiceAssistantClient(
        server_url=args.server_url,
        enable_tts=not args.no_tts
    )
    
    if args.calibrate:
        client.recorder.calibrate_silence_threshold()
        client.recorder.cleanup()
        return
    
    try:
        asyncio.run(client.run_interactive())
    except KeyboardInterrupt:
        print("\nShutting down...")


if __name__ == "__main__":
    main()
