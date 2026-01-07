"""Speech synthesis module for the Jarvis Voice Assistant.

This module provides text-to-speech functionality using pyttsx3 for offline
speech synthesis and Piper for neural TTS. It defines an abstract base class 
for speech synthesizers and concrete implementations.
"""

import io
import wave
from abc import ABC, abstractmethod
from typing import Optional

import pyttsx3

from jarvis.src.voice.exceptions import SpeechSynthesisError


class SpeechSynthesizer(ABC):
    """Abstract base class for speech synthesis.
    
    This class defines the interface for speech synthesizers. Implementations
    must provide methods to convert text to speech and stop playback.
    """
    
    @abstractmethod
    def speak(self, text: str) -> None:
        """Convert text to speech and play it.
        
        This method blocks until speech is complete.
        
        Args:
            text: The text to convert to speech.
            
        Raises:
            SpeechSynthesisError: If speech synthesis fails.
        """
        pass
    
    @abstractmethod
    def stop(self) -> None:
        """Stop current speech playback.
        
        This method interrupts any ongoing speech synthesis.
        """
        pass


class Pyttsx3Synthesizer(SpeechSynthesizer):
    """Speech synthesizer using pyttsx3 (offline TTS).
    
    This implementation uses pyttsx3 for offline text-to-speech synthesis.
    It supports configurable speech rate and volume.
    
    Attributes:
        _engine: The pyttsx3 engine instance.
        _rate: Speech rate in words per minute.
        _volume: Speech volume (0.0 to 1.0).
    """
    
    def __init__(self, rate: int = 150, volume: float = 1.0) -> None:
        """Initialize the pyttsx3 speech synthesizer.
        
        Args:
            rate: Speech rate in words per minute. Default is 150.
            volume: Speech volume from 0.0 to 1.0. Default is 1.0.
            
        Raises:
            SpeechSynthesisError: If the TTS engine fails to initialize.
        """
        self._rate = rate
        self._volume = volume
        self._engine: pyttsx3.Engine | None = None
        
        try:
            self._engine = pyttsx3.init()
            self._engine.setProperty('rate', self._rate)
            self._engine.setProperty('volume', self._volume)
        except Exception as e:
            raise SpeechSynthesisError(f"Failed to initialize TTS engine: {e}") from e
    
    def speak(self, text: str) -> None:
        """Convert text to speech and play it.
        
        This method blocks until speech is complete.
        
        Args:
            text: The text to convert to speech.
            
        Raises:
            SpeechSynthesisError: If speech synthesis fails.
        """
        if not text:
            return
            
        if self._engine is None:
            raise SpeechSynthesisError("TTS engine not initialized")
        
        try:
            self._engine.say(text)
            self._engine.runAndWait()
        except Exception as e:
            raise SpeechSynthesisError(f"Speech synthesis failed: {e}") from e
    
    def stop(self) -> None:
        """Stop current speech playback.
        
        This method interrupts any ongoing speech synthesis.
        """
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                # Ignore errors when stopping - best effort
                pass


class PiperSynthesizer(SpeechSynthesizer):
    """Speech synthesizer using Piper TTS (neural offline TTS).
    
    This implementation uses Piper for high-quality neural text-to-speech synthesis.
    Piper runs locally and produces natural-sounding speech.
    
    Requires downloading a voice model (.onnx file) from:
    https://github.com/rhasspy/piper/releases
    
    Recommended voices:
    - en_US-lessac-medium: Natural American English male voice
    - en_US-amy-medium: Natural American English female voice
    - en_GB-alan-medium: British English male voice
    
    Attributes:
        _model_path: Path to the Piper .onnx model file.
        _voice: The loaded Piper voice instance.
        _is_speaking: Flag to track if currently speaking.
    """
    
    def __init__(self, model_path: str) -> None:
        """Initialize the Piper speech synthesizer.
        
        Args:
            model_path: Path to the Piper .onnx voice model file.
                       The corresponding .json config file should be in the same directory.
            
        Raises:
            SpeechSynthesisError: If the model fails to load.
        """
        self._model_path = model_path
        self._voice = None
        self._is_speaking = False
        self._should_stop = False
        
        try:
            from piper import PiperVoice
            self._voice = PiperVoice.load(model_path)
        except ImportError:
            raise SpeechSynthesisError(
                "Piper TTS not installed. Install with: pip install piper-tts"
            )
        except Exception as e:
            raise SpeechSynthesisError(f"Failed to load Piper model: {e}") from e
    
    def speak(self, text: str) -> None:
        """Convert text to speech and play it using Piper.
        
        This method blocks until speech is complete.
        
        Args:
            text: The text to convert to speech.
            
        Raises:
            SpeechSynthesisError: If speech synthesis fails.
        """
        if not text:
            return
            
        if self._voice is None:
            raise SpeechSynthesisError("Piper voice not loaded")
        
        self._is_speaking = True
        self._should_stop = False
        
        try:
            import sounddevice as sd
            import numpy as np
            
            # Get sample rate from voice config
            sample_rate = self._voice.config.sample_rate
            
            # Synthesize and collect audio chunks
            audio_chunks = []
            for chunk in self._voice.synthesize(text):
                if self._should_stop:
                    break
                audio_chunks.append(chunk.audio_int16_bytes)
            
            if self._should_stop:
                return
            
            # Combine all chunks and convert to numpy array
            audio_data = b''.join(audio_chunks)
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            
            # Play audio (blocking)
            if not self._should_stop and len(audio_array) > 0:
                sd.play(audio_array, sample_rate)
                sd.wait()
                
        except ImportError as e:
            raise SpeechSynthesisError(
                "sounddevice not installed. Install with: pip install sounddevice"
            ) from e
        except Exception as e:
            raise SpeechSynthesisError(f"Piper speech synthesis failed: {e}") from e
        finally:
            self._is_speaking = False
    
    def stop(self) -> None:
        """Stop current speech playback.
        
        This method interrupts any ongoing speech synthesis.
        """
        self._should_stop = True
        if self._is_speaking:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                # Ignore errors when stopping - best effort
                pass
