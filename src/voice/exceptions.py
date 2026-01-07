"""Custom exception hierarchy for the Jarvis Voice Assistant.

This module defines all custom exceptions used throughout the voice assistant,
providing a clear hierarchy for error handling and recovery.
"""


class VoiceAssistantError(Exception):
    """Base exception for all voice assistant errors.
    
    All custom exceptions in the voice assistant inherit from this class,
    allowing for broad exception catching when needed.
    """
    pass


class SpeechRecognitionError(VoiceAssistantError):
    """Raised when speech recognition fails.
    
    This exception is raised when the speech recognizer encounters
    an error during audio capture or transcription.
    """
    pass


class MicrophoneUnavailableError(SpeechRecognitionError):
    """Raised when the microphone is not available.
    
    This exception is raised when the microphone cannot be accessed,
    either because it doesn't exist or is being used by another application.
    """
    pass


class AIProcessingError(VoiceAssistantError):
    """Raised when AI processing fails.
    
    This exception is raised when the AI processor encounters an error,
    such as when the Ollama server is unavailable or the model fails.
    """
    pass


class SpeechSynthesisError(VoiceAssistantError):
    """Raised when speech synthesis fails.
    
    This exception is raised when the text-to-speech engine
    encounters an error during audio generation or playback.
    """
    pass
