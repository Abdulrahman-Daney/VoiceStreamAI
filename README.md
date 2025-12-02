# Voice AI Assistant

A Python-based Voice AI Assistant with real-time streaming pipeline using FastAPI (server) and a Python client script.

## Overview

This application creates a complete voice AI pipeline:
1. **Capture** - Records user voice from microphone in real-time
2. **Transcribe** - Converts speech to text using Google Speech Recognition (free)
3. **Process** - Sends transcribed text to Dify LLM backend
4. **Respond** - Receives AI response and converts to speech using pyttsx3
5. **Playback** - Plays the audio response to the user

## Architecture

```
┌─────────────────┐     WebSocket     ┌─────────────────┐     HTTP      ┌─────────────┐
│  Client Script  │ ◄──────────────► │  FastAPI Server │ ◄───────────► │  Dify API   │
│  (client.py)    │                   │  (server.py)    │               │  (LLM)      │
└─────────────────┘                   └─────────────────┘               └─────────────┘
        │                                     │
        ▼                                     ▼
   Microphone                        Speech Recognition
   + Speaker                         + TTS Engine
```

## Project Structure

```
├── server.py         # FastAPI server with WebSocket support
├── client.py         # Python client for mic capture & playback
├── requirements.txt  # Python dependencies
└── README.md         # This documentation
```

## Setup Instructions

### 1. Environment Variables

Set the following environment variables (Secrets):

- `DIFY_API_KEY` - Your Dify API key (required for LLM functionality)
- `DIFY_API_URL` - Dify API endpoint (optional, defaults to cloud endpoint)

### 2. Running the Server

The server runs automatically via the configured workflow, or manually:

```bash
python server.py
```

The server starts on `http://0.0.0.0:5000` with these endpoints:
- `/` - Health check and API info
- `/health` - Health check endpoint
- `/ws/voice` - WebSocket endpoint for voice processing
- `/api/test-llm` - Test endpoint for LLM integration

### 3. Running the Client

Run the client script separately (designed for local machine with microphone):

```bash
python client.py --server-url ws://localhost:5000/ws/voice
```

**Note**: The client requires a working microphone and speaker, which may not be available in cloud environments like Replit.

## WebSocket Protocol

### Client → Server Messages

| Type | Description | Payload |
|------|-------------|---------|
| `audio` | Audio chunk | `{"type": "audio", "data": "<base64>"}` |
| `end_audio` | End of audio | `{"type": "end_audio"}` |
| `text` | Direct text input | `{"type": "text", "data": "message"}` |
| `ping` | Keep-alive | `{"type": "ping"}` |
| `reset` | Reset conversation | `{"type": "reset"}` |

### Server → Client Messages

| Type | Description | Payload |
|------|-------------|---------|
| `connected` | Connection confirmed | `{"type": "connected", "dify_configured": bool}` |
| `transcription` | Speech-to-text result | `{"type": "transcription", "text": "..."}` |
| `response` | LLM response | `{"type": "response", "text": "...", "success": bool}` |
| `processing` | Status update | `{"type": "processing", "message": "..."}` |
| `error` | Error message | `{"type": "error", "message": "..."}` |

## Features

### Implemented (MVP)
- FastAPI server with WebSocket streaming
- Real-time audio capture and transmission
- Speech-to-text using Google Speech Recognition
- Dify API integration for LLM responses
- Text-to-speech using pyttsx3 with audio streaming
- Voice activity detection (silence detection)
- Live transcription display
- Error handling and reconnection logic
- Per-connection conversation isolation (each client has own session)
- Non-blocking async operations using thread pool

### Optional Enhancements (Future)
- Advanced noise cancellation
- Coqui TTS for higher quality voices
- Web-based UI with HTML5 audio APIs
- Conversation history persistence
- Multi-language support

## Dependencies

- **FastAPI** - Web framework with WebSocket support
- **uvicorn** - ASGI server
- **websockets** - WebSocket client library
- **SpeechRecognition** - Speech-to-text library
- **pyttsx3** - Text-to-speech engine
- **PyAudio** - Audio capture/playback
- **numpy** - Audio processing
- **requests** - HTTP client for Dify API

## User Preferences

- Use free and open-source technologies
- Keep architecture simple and modular
- Include clear documentation and code comments

## Recent Changes

- Initial implementation of Voice AI Assistant
- Created server.py with FastAPI and WebSocket support
- Created client.py with microphone capture and voice activity detection
- Integrated Dify API for LLM backend
- Added speech recognition and TTS capabilities
