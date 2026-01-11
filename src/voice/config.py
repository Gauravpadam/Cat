"""Configuration module for the Cat Voice Assistant.

This module defines configuration dataclasses and enums for the voice assistant,
including settings for speech recognition (Whisper), AI processing (LangChain Ollama),
and text-to-speech (pyttsx3).
"""

from dataclasses import dataclass, field
from enum import Enum


class WhisperModelSize(Enum):
    """Available Whisper model sizes for speech recognition.
    
    Smaller models are faster but less accurate.
    Larger models are more accurate but require more resources.
    """
    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class AIBackend(Enum):
    """Available AI backends for response generation."""
    LANGCHAIN_OLLAMA = "langchain_ollama"


class TTSBackend(Enum):
    """Available TTS backends for speech synthesis.
    
    PYTTSX3: Basic offline TTS (robotic but reliable)
    PIPER: Neural TTS with natural-sounding voices (requires model download)
    """
    PYTTSX3 = "pyttsx3"
    PIPER = "piper"


@dataclass
class AssistantConfig:
    """Configuration for the voice assistant.
    
    This dataclass holds all configuration options for the voice assistant,
    including speech recognition, AI processing, and text-to-speech settings.
    
    Attributes:
        whisper_model: Whisper model size for speech recognition
        listen_timeout: Maximum time to wait for speech to start (seconds)
        phrase_timeout: Maximum pause between words before considering speech complete
        ai_backend: AI backend to use for response generation
        ai_model: Model name for the AI backend
        ollama_base_url: Base URL for Ollama server
        ai_temperature: Temperature for AI response generation (0.0-1.0)
        system_prompt: System prompt for the AI assistant
        speech_rate: Speech rate for text-to-speech (words per minute)
        speech_volume: Volume for text-to-speech (0.0-1.0)
        exit_commands: Tuple of commands that trigger graceful shutdown
    """
    # Speech recognition settings (Whisper)
    whisper_model: WhisperModelSize = WhisperModelSize.BASE
    listen_timeout: float = 5.0
    phrase_timeout: float = 3.0
    
    # AI settings (LangChain + Ollama)
    ai_backend: AIBackend = AIBackend.LANGCHAIN_OLLAMA
    ai_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"
    ai_temperature: float = 0.7
    system_prompt: str = "You are Cat, a helpful voice assistant. Keep responses concise and conversational."
    
    # TTS settings
    tts_backend: TTSBackend = TTSBackend.PYTTSX3
    speech_rate: int = 150
    speech_volume: float = 1.0
    piper_model_path: str | None = None  # Path to Piper .onnx model file
    
    # Exit commands
    exit_commands: tuple[str, ...] = field(
        default_factory=lambda: ("exit", "quit", "goodbye", "stop")
    )
    
    # Agent mode settings
    agent_mode: bool = False
    agent_system_prompt: str = ""  # Uses default from agent.py if empty
    
    # Vision settings
    enable_vision: bool = False
    camera_index: int = 0
    vision_confidence: float = 0.5
    
    def __post_init__(self) -> None:
        """Validate configuration values after initialization."""
        if self.listen_timeout <= 0:
            raise ValueError("listen_timeout must be positive")
        if self.phrase_timeout <= 0:
            raise ValueError("phrase_timeout must be positive")
        if not 0.0 <= self.ai_temperature <= 1.0:
            raise ValueError("ai_temperature must be between 0.0 and 1.0")
        if not 0.0 <= self.speech_volume <= 1.0:
            raise ValueError("speech_volume must be between 0.0 and 1.0")
        if self.speech_rate <= 0:
            raise ValueError("speech_rate must be positive")
