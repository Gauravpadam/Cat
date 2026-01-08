"""LangGraph tools for the Cat Voice Agent.

This module provides tools that allow the LangGraph ReAct agent to
interact with the user through voice - listening and speaking.
"""

from typing import Optional
from langchain_core.tools import tool

from cat.src.voice.speech_recognizer import SpeechRecognizer, WhisperSpeechRecognizer
from cat.src.voice.speech_synthesizer import SpeechSynthesizer, Pyttsx3Synthesizer


# Global instances that will be set by the agent
_recognizer: Optional[SpeechRecognizer] = None
_synthesizer: Optional[SpeechSynthesizer] = None


def set_recognizer(recognizer: SpeechRecognizer) -> None:
    """Set the global speech recognizer instance for tools to use."""
    global _recognizer
    _recognizer = recognizer


def set_synthesizer(synthesizer: SpeechSynthesizer) -> None:
    """Set the global speech synthesizer instance for tools to use."""
    global _synthesizer
    _synthesizer = synthesizer


@tool
def listen() -> str:
    """Listen for user speech and return the transcribed text.
    
    Use this tool when you need to hear what the user is saying.
    The tool will capture audio from the microphone and transcribe it.
    
    Returns:
        The transcribed text from the user's speech, or a message indicating
        no speech was detected.
    """
    if _recognizer is None:
        return "Error: Speech recognizer not initialized"
    
    try:
        print("[Tool] Listening for speech...")
        text = _recognizer.listen()
        if text is None:
            print("[Tool] No speech detected")
            return "[No speech detected - user is silent]"
        print(f"[Tool] Heard: {text}")
        return text
    except Exception as e:
        print(f"[Tool] Listen error: {e}")
        return f"Error listening: {e}"


@tool
def speak(message: str) -> str:
    """Speak a message to the user using text-to-speech.
    
    Use this tool to communicate with the user by speaking out loud.
    The message will be converted to speech and played through the speakers.
    
    Args:
        message: The text message to speak to the user.
        
    Returns:
        Confirmation that the message was spoken.
    """
    if _synthesizer is None:
        return "Error: Speech synthesizer not initialized"
    
    if not message:
        return "Error: No message provided to speak"
    
    try:
        print(f"[Tool] Speaking: {message}")
        # Pause recognizer during speech to avoid feedback
        if _recognizer is not None:
            _recognizer.pause()
        
        _synthesizer.speak(message)
        
        # Resume recognizer after speech
        if _recognizer is not None:
            _recognizer.resume()
        
        return f"Spoke: {message}"
    except Exception as e:
        print(f"[Tool] Speak error: {e}")
        # Make sure to resume recognizer even on error
        if _recognizer is not None:
            _recognizer.resume()
        return f"Error speaking: {e}"
