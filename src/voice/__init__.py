"""Voice interface components for speech-to-text and text-to-speech.

This package contains the voice assistant components:
- SpeechRecognizer: Whisper-based speech-to-text
- SpeechSynthesizer: pyttsx3-based text-to-speech
- AIProcessor: LangChain Ollama-based AI processing
- VoiceAssistant: Main orchestrator
"""

from cat.src.voice.config import (
    AssistantConfig,
    WhisperModelSize,
    AIBackend,
    TTSBackend,
)
from cat.src.voice.exceptions import (
    VoiceAssistantError,
    SpeechRecognitionError,
    MicrophoneUnavailableError,
    AIProcessingError,
    SpeechSynthesisError,
)
from cat.src.voice.models import (
    ConversationContext,
    MessageRole,
    create_message,
)
from cat.src.voice.ai_processor import (
    AIProcessor,
    LangChainOllamaProcessor,
)
from cat.src.voice.speech_recognizer import (
    SpeechRecognizer,
    WhisperSpeechRecognizer,
)
from cat.src.voice.speech_synthesizer import (
    SpeechSynthesizer,
    Pyttsx3Synthesizer,
    PiperSynthesizer,
)
from cat.src.voice.voice_assistant import VoiceAssistant
from cat.src.voice.tools import listen, speak, set_recognizer, set_synthesizer
from cat.src.voice.agent import VoiceAgent

__all__ = [
    # Config
    "AssistantConfig",
    "WhisperModelSize",
    "AIBackend",
    "TTSBackend",
    # Exceptions
    "VoiceAssistantError",
    "SpeechRecognitionError",
    "MicrophoneUnavailableError",
    "AIProcessingError",
    "SpeechSynthesisError",
    # Models
    "ConversationContext",
    "MessageRole",
    "create_message",
    # AI Processor
    "AIProcessor",
    "LangChainOllamaProcessor",
    # Speech Recognizer
    "SpeechRecognizer",
    "WhisperSpeechRecognizer",
    # Speech Synthesizer
    "SpeechSynthesizer",
    "Pyttsx3Synthesizer",
    "PiperSynthesizer",
    # Voice Assistant
    "VoiceAssistant",
    # Tools
    "listen",
    "speak",
    "set_recognizer",
    "set_synthesizer",
    # Agent
    "VoiceAgent",
]
