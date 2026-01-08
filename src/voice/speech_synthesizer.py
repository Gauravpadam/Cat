"""Speech synthesis module for the Cat Voice Assistant.

This module provides text-to-speech functionality using pyttsx3 for offline
speech synthesis and Piper for neural TTS. It defines an abstract base class 
for speech synthesizers and concrete implementations.
"""

import io
import time
import wave
from abc import ABC, abstractmethod
from typing import Optional, Callable

import pyttsx3

from cat.src.voice.exceptions import SpeechSynthesisError


# Type alias for amplitude callback
AmplitudeCallback = Callable[[float], None]


class SpeechSynthesizer(ABC):
    """Abstract base class for speech synthesis.
    
    This class defines the interface for speech synthesizers. Implementations
    must provide methods to convert text to speech and stop playback.
    """
    
    def __init__(self) -> None:
        """Initialize the synthesizer."""
        self._amplitude_callback: Optional[AmplitudeCallback] = None
    
    def set_amplitude_callback(self, callback: Optional[AmplitudeCallback]) -> None:
        """Set callback to receive amplitude values during speech.
        
        Args:
            callback: Function that receives amplitude (0.0-1.0) during playback.
                     Set to None to disable.
        """
        self._amplitude_callback = callback
    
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
    
    Note: pyttsx3 doesn't expose audio stream, so amplitude callback
    simulates mouth movement by cycling through states while speaking.
    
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
        super().__init__()
        self._rate = rate
        self._volume = volume
        self._engine: pyttsx3.Engine | None = None
        self._is_speaking = False
        
        try:
            self._engine = pyttsx3.init()
            self._engine.setProperty('rate', self._rate)
            self._engine.setProperty('volume', self._volume)
        except Exception as e:
            raise SpeechSynthesisError(f"Failed to initialize TTS engine: {e}") from e
    
    def speak(self, text: str) -> None:
        """Convert text to speech and play it.
        
        This method blocks until speech is complete.
        Simulates amplitude by cycling values if callback is set.
        
        Args:
            text: The text to convert to speech.
            
        Raises:
            SpeechSynthesisError: If speech synthesis fails.
        """
        if not text:
            return
            
        if self._engine is None:
            raise SpeechSynthesisError("TTS engine not initialized")
        
        self._is_speaking = True
        
        try:
            # If we have a callback, simulate mouth movement
            if self._amplitude_callback:
                import threading
                
                def animate_mouth():
                    """Cycle through amplitude values while speaking."""
                    amplitudes = [0.2, 0.5, 0.8, 0.5, 0.3, 0.6, 0.9, 0.4]
                    idx = 0
                    while self._is_speaking:
                        self._amplitude_callback(amplitudes[idx % len(amplitudes)])
                        idx += 1
                        time.sleep(0.1)
                    self._amplitude_callback(0.0)
                
                anim_thread = threading.Thread(target=animate_mouth, daemon=True)
                anim_thread.start()
            
            self._engine.say(text)
            self._engine.runAndWait()
        except Exception as e:
            raise SpeechSynthesisError(f"Speech synthesis failed: {e}") from e
        finally:
            self._is_speaking = False
            if self._amplitude_callback:
                self._amplitude_callback(0.0)
    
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
    
    Supports amplitude callback with real audio amplitude values.
    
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
        super().__init__()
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
        Calls amplitude callback with real audio amplitude values.
        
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
            
            # Play audio with amplitude callback
            if not self._should_stop and len(audio_array) > 0:
                if self._amplitude_callback:
                    # Play in chunks to get amplitude
                    chunk_size = int(sample_rate * 0.05)  # 50ms chunks
                    
                    # Start non-blocking playback
                    sd.play(audio_array, sample_rate)
                    
                    # Calculate and send amplitude while playing
                    total_samples = len(audio_array)
                    for i in range(0, total_samples, chunk_size):
                        if self._should_stop:
                            sd.stop()
                            break
                        
                        chunk = audio_array[i:i + chunk_size]
                        # Calculate RMS amplitude
                        rms = np.sqrt(np.mean(chunk.astype(np.float32) ** 2))
                        # Normalize to 0-1 range (16-bit audio max is 32768)
                        amplitude = min(1.0, rms / 8000)  # Adjusted for typical speech
                        self._amplitude_callback(amplitude)
                        
                        time.sleep(0.05)  # Match chunk duration
                    
                    sd.wait()
                    self._amplitude_callback(0.0)
                else:
                    # Simple blocking playback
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
            if self._amplitude_callback:
                self._amplitude_callback(0.0)
    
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
