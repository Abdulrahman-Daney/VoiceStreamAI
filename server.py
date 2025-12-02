"""
Voice AI Assistant - FastAPI Server
====================================
This server handles the voice AI pipeline:
1. Receives audio data via WebSocket from the client
2. Transcribes audio to text using SpeechRecognition
3. Sends the transcribed text to Dify LLM API
4. Returns the LLM response to the client
5. Optionally generates TTS audio

Data Flow:
----------
Client (audio bytes) -> WebSocket -> Server (transcribe) -> Dify API -> Response -> Client

Required Environment Variables:
- DIFY_API_KEY: Your Dify API key
- DIFY_API_URL: Your Dify API endpoint (optional, defaults to cloud endpoint)
"""

import os
import io
import json
import wave
import base64
import tempfile
import asyncio
from typing import Optional
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import speech_recognition as sr
import requests
import pyttsx3
import numpy as np


DIFY_API_KEY = os.environ.get("DIFY_API_KEY", "app-NValkQCPjBWFz4ObDFGVAhqv")
DIFY_API_URL = os.environ.get("DIFY_API_URL", "https://api.dify.ai/v1/chat-messages")

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit audio


@dataclass
class SessionState:
    """Per-connection session state to isolate conversations."""
    conversation_id: Optional[str] = None
    audio_buffer: bytearray = field(default_factory=bytearray)
    user_id: str = field(default_factory=lambda: f"user_{id(object())}")


class DifyClient:
    """Client for interacting with Dify LLM API."""
    
    def __init__(self, api_key: str, api_url: str):
        self.api_key = api_key
        self.api_url = api_url
    
    def send_message(
        self, 
        message: str, 
        conversation_id: Optional[str] = None,
        user_id: str = "voice-assistant-user"
    ) -> dict:
        """
        Send a message to Dify and get a response.
        
        Args:
            message: The user's message text
            conversation_id: Optional conversation ID for context
            user_id: Unique identifier for the user
            
        Returns:
            Dictionary containing the response and conversation ID
        """
        if not self.api_key:
            return {
                "success": False,
                "error": "DIFY_API_KEY not configured. Please set the environment variable.",
                "response": "I'm sorry, but the AI backend is not configured. Please set up your Dify API key.",
                "conversation_id": None
            }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "inputs": {},
            "query": message,
            "response_mode": "blocking",
            "user": user_id
        }
        
        if conversation_id:
            payload["conversation_id"] = conversation_id
        
        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            
            data = response.json()
            new_conversation_id = data.get("conversation_id")
            
            return {
                "success": True,
                "response": data.get("answer", "No response received."),
                "conversation_id": new_conversation_id
            }
            
        except requests.exceptions.Timeout:
            return {
                "success": False,
                "error": "Request timed out",
                "response": "I'm sorry, the request timed out. Please try again.",
                "conversation_id": conversation_id
            }
        except requests.exceptions.RequestException as e:
            return {
                "success": False,
                "error": str(e),
                "response": f"I encountered an error communicating with the AI backend: {str(e)}",
                "conversation_id": conversation_id
            }


class AudioTranscriber:
    """Handles audio transcription using SpeechRecognition library."""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8
    
    def transcribe_audio(self, audio_data: bytes, sample_rate: int = SAMPLE_RATE) -> dict:
        """
        Transcribe audio bytes to text.
        
        Args:
            audio_data: Raw audio bytes (16-bit PCM)
            sample_rate: Sample rate of the audio
            
        Returns:
            Dictionary containing transcription result or error
        """
        try:
            audio = sr.AudioData(audio_data, sample_rate, SAMPLE_WIDTH)
            
            try:
                text = self.recognizer.recognize_google(audio)
                return {
                    "success": True,
                    "text": text,
                    "engine": "google"
                }
            except sr.UnknownValueError:
                return {
                    "success": False,
                    "error": "Could not understand audio",
                    "text": ""
                }
            except sr.RequestError as e:
                return {
                    "success": False,
                    "error": f"Speech recognition service error: {e}",
                    "text": ""
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Audio processing error: {e}",
                "text": ""
            }


class TTSEngine:
    """Text-to-Speech engine using pyttsx3 with timeout protection."""
    
    TTS_TIMEOUT = 10  # seconds
    
    def __init__(self):
        self.engine = None
        self._initialized = False
        self._init_failed = False
        self._lock = asyncio.Lock()
    
    def _init_engine(self):
        """Initialize the TTS engine (called in thread)."""
        if self._initialized:
            return True
        if self._init_failed:
            return False
        try:
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)
            self.engine.setProperty('volume', 0.9)
            voices = self.engine.getProperty('voices')
            if voices:
                self.engine.setProperty('voice', voices[0].id)
            self._initialized = True
            return True
        except Exception as e:
            print(f"TTS initialization error: {e}")
            self._init_failed = True
            self._initialized = False
            return False
    
    def _generate_audio_sync(self, text: str) -> Optional[bytes]:
        """
        Synchronously convert text to speech (runs in thread).
        
        Args:
            text: Text to convert to speech
            
        Returns:
            Audio bytes, or None on error
        """
        if not self._init_engine():
            return None
        
        try:
            temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            temp_path = temp_file.name
            temp_file.close()
            
            self.engine.save_to_file(text, temp_path)
            self.engine.runAndWait()
            
            if os.path.exists(temp_path) and os.path.getsize(temp_path) > 0:
                with open(temp_path, 'rb') as f:
                    audio_bytes = f.read()
                os.unlink(temp_path)
                return audio_bytes
            return None
        except Exception as e:
            print(f"TTS error: {e}")
            return None
    
    async def text_to_speech(self, text: str, timeout: float = None) -> Optional[bytes]:
        """
        Async wrapper to convert text to speech with timeout.
        
        Args:
            text: Text to convert to speech
            timeout: Timeout in seconds (defaults to TTS_TIMEOUT)
            
        Returns:
            Audio bytes, or None on error/timeout
        """
        if timeout is None:
            timeout = self.TTS_TIMEOUT
            
        async with self._lock:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._generate_audio_sync, text),
                    timeout=timeout
                )
            except asyncio.TimeoutError:
                print(f"TTS timed out after {timeout}s")
                self._init_failed = True
                return None
            except Exception as e:
                print(f"TTS async error: {e}")
                return None


dify_client = DifyClient(DIFY_API_KEY, DIFY_API_URL)
transcriber = AudioTranscriber()
tts_engine = TTSEngine()

active_connections: list[WebSocket] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    print("Voice AI Assistant Server starting...")
    print(f"Dify API configured: {'Yes' if DIFY_API_KEY else 'No - Please set DIFY_API_KEY'}")
    yield
    print("Voice AI Assistant Server shutting down...")


app = FastAPI(
    title="Voice AI Assistant",
    description="Real-time voice AI assistant with speech-to-text, LLM, and TTS capabilities",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Health check and API information endpoint."""
    return {
        "status": "running",
        "service": "Voice AI Assistant",
        "version": "1.0.0",
        "endpoints": {
            "websocket": "/ws/voice",
            "health": "/health",
            "test_llm": "/api/test-llm"
        },
        "dify_configured": bool(DIFY_API_KEY)
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "dify_configured": bool(DIFY_API_KEY)}


@app.post("/api/test-llm")
async def test_llm(message: str = "Hello, how are you?"):
    """Test endpoint for Dify LLM integration."""
    result = await asyncio.to_thread(dify_client.send_message, message)
    return result


async def process_audio_and_respond(
    websocket: WebSocket,
    session: SessionState,
    enable_tts: bool = True
):
    """
    Process audio buffer, get LLM response, and optionally generate TTS.
    Runs blocking operations in thread pool to avoid blocking event loop.
    """
    if len(session.audio_buffer) == 0:
        await websocket.send_json({
            "type": "error",
            "message": "No audio data received"
        })
        return
    
    await websocket.send_json({
        "type": "processing",
        "message": "Transcribing audio..."
    })
    
    transcription = await asyncio.to_thread(
        transcriber.transcribe_audio,
        bytes(session.audio_buffer)
    )
    
    session.audio_buffer.clear()
    
    if not transcription["success"] or not transcription["text"]:
        await websocket.send_json({
            "type": "error",
            "message": transcription.get("error", "Could not transcribe audio")
        })
        return
    
    await websocket.send_json({
        "type": "transcription",
        "text": transcription["text"]
    })
    
    await websocket.send_json({
        "type": "processing",
        "message": "Getting AI response..."
    })
    
    llm_response = await asyncio.to_thread(
        dify_client.send_message,
        transcription["text"],
        session.conversation_id,
        session.user_id
    )
    
    session.conversation_id = llm_response.get("conversation_id")
    
    await websocket.send_json({
        "type": "response",
        "text": llm_response["response"],
        "success": llm_response["success"]
    })
    
    if enable_tts and llm_response["success"]:
        await websocket.send_json({
            "type": "processing",
            "message": "Generating speech..."
        })
        
        audio_bytes = await tts_engine.text_to_speech(llm_response["response"])
        
        if audio_bytes:
            encoded_audio = base64.b64encode(audio_bytes).decode('utf-8')
            await websocket.send_json({
                "type": "audio_response",
                "data": encoded_audio,
                "format": "wav"
            })


async def process_text_and_respond(
    websocket: WebSocket,
    text: str,
    session: SessionState,
    enable_tts: bool = True
):
    """
    Process text input, get LLM response, and optionally generate TTS.
    """
    await websocket.send_json({
        "type": "processing",
        "message": "Getting AI response..."
    })
    
    llm_response = await asyncio.to_thread(
        dify_client.send_message,
        text,
        session.conversation_id,
        session.user_id
    )
    
    session.conversation_id = llm_response.get("conversation_id")
    
    await websocket.send_json({
        "type": "response",
        "text": llm_response["response"],
        "success": llm_response["success"]
    })
    
    if enable_tts and llm_response["success"]:
        await websocket.send_json({
            "type": "processing",
            "message": "Generating speech..."
        })
        
        audio_bytes = await tts_engine.text_to_speech(llm_response["response"])
        
        if audio_bytes:
            encoded_audio = base64.b64encode(audio_bytes).decode('utf-8')
            await websocket.send_json({
                "type": "audio_response",
                "data": encoded_audio,
                "format": "wav"
            })


@app.websocket("/ws/voice")
async def websocket_voice_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time voice processing.
    Each connection gets its own isolated session state.
    
    Protocol:
    ---------
    Client sends:
    - JSON: {"type": "audio", "data": "<base64 audio>"} - Audio chunk
    - JSON: {"type": "end_audio", "enable_tts": true} - Signal end of audio stream
    - JSON: {"type": "text", "data": "message", "enable_tts": true} - Direct text input
    - JSON: {"type": "ping"} - Keep-alive ping
    - JSON: {"type": "reset"} - Reset conversation for this session
    
    Server sends:
    - JSON: {"type": "transcription", "text": "..."} - Live transcription
    - JSON: {"type": "response", "text": "..."} - LLM response
    - JSON: {"type": "audio_response", "data": "<base64 wav>", "format": "wav"} - TTS audio
    - JSON: {"type": "error", "message": "..."} - Error messages
    - JSON: {"type": "pong"} - Keep-alive response
    """
    await websocket.accept()
    active_connections.append(websocket)
    
    session = SessionState()
    
    try:
        await websocket.send_json({
            "type": "connected",
            "message": "Connected to Voice AI Assistant",
            "dify_configured": bool(DIFY_API_KEY),
            "session_id": session.user_id
        })
        
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=300)
                message = json.loads(data)
                
                msg_type = message.get("type", "")
                
                if msg_type == "ping":
                    await websocket.send_json({"type": "pong"})
                    
                elif msg_type == "audio":
                    audio_chunk = base64.b64decode(message.get("data", ""))
                    session.audio_buffer.extend(audio_chunk)
                    
                    await websocket.send_json({
                        "type": "audio_received",
                        "bytes": len(audio_chunk)
                    })
                    
                elif msg_type == "end_audio":
                    enable_tts = message.get("enable_tts", True)
                    await process_audio_and_respond(websocket, session, enable_tts)
                
                elif msg_type == "text":
                    text = message.get("data", "").strip()
                    if text:
                        enable_tts = message.get("enable_tts", True)
                        await process_text_and_respond(websocket, text, session, enable_tts)
                
                elif msg_type == "reset":
                    session.conversation_id = None
                    session.audio_buffer.clear()
                    await websocket.send_json({
                        "type": "reset",
                        "message": "Conversation reset"
                    })
                    
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})
                
    except WebSocketDisconnect:
        print(f"Client {session.user_id} disconnected")
    except Exception as e:
        print(f"WebSocket error for {session.user_id}: {e}")
        try:
            await websocket.send_json({
                "type": "error",
                "message": f"Server error: {str(e)}"
            })
        except:
            pass
    finally:
        if websocket in active_connections:
            active_connections.remove(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
