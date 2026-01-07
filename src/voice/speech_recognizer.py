"""Speech recognition module for the Jarvis Voice Assistant.

This module provides speech recognition capabilities using OpenAI Whisper
running locally for speech-to-text conversion.
"""

from abc import ABC, abstractmethod
import io
import tempfile
import threading
import wave
from typing import Optional

import numpy as np

from jarvis.src.voice.exceptions import (
    SpeechRecognitionError,
    MicrophoneUnavailableError,
)


class SpeechRecognizer(ABC):
    """Abstract base class for speech recognition.
    
    This class defines the interface for speech recognition implementations.
    Concrete implementations must provide methods for listening to audio,
    pausing, and resuming the recognition process.
    
    Requirements:
        - 1.1: Continuous listening for audio input
        - 1.2: Continuous audio capture from microphone
        - 3.3: Pause listening during speech output
    """
    
    @abstractmethod
    def listen(self) -> Optional[str]:
        """Listen for speech and return transcribed text.
        
        This method blocks until speech is detected and transcribed,
        or until the timeout period expires.
        
        Returns:
            Transcribed text if speech was detected, None if no speech
            was detected within the timeout period.
            
        Raises:
            SpeechRecognitionError: If transcription fails
            MicrophoneUnavailableError: If microphone cannot be accessed
        """
        pass
    
    @abstractmethod
    def pause(self) -> None:
        """Pause listening for speech.
        
        This method is used to temporarily stop audio capture,
        typically during speech output to avoid feedback.
        """
        pass
    
    @abstractmethod
    def resume(self) -> None:
        """Resume listening after a pause.
        
        This method resumes audio capture after it was paused.
        """
        pass


class WhisperSpeechRecognizer(SpeechRecognizer):
    """Speech recognizer using OpenAI Whisper running locally.
    
    This implementation uses the Whisper model for speech-to-text conversion
    and PyAudio for audio capture from the microphone.
    
    Requirements:
        - 1.1: Begin listening immediately when started
        - 1.2: Continuously capture audio from default microphone
        - 1.3: Convert detected speech to text
        - 1.4: Handle microphone unavailability gracefully
        - 1.5: Continue listening on timeout without error
    
    Attributes:
        model_size: Whisper model size (tiny, base, small, medium, large)
        timeout: Maximum time to wait for speech to start (seconds)
        phrase_timeout: Maximum pause between words before speech is complete
    """
    
    # Audio recording parameters
    SAMPLE_RATE = 16000  # Whisper expects 16kHz audio
    CHANNELS = 1  # Mono audio
    CHUNK_SIZE = 1024  # Audio buffer size
    FORMAT_WIDTH = 2  # 16-bit audio (2 bytes)
    
    def __init__(
        self,
        model_size: str = "base",
        timeout: float = 5.0,
        phrase_timeout: float = 3.0,
    ) -> None:
        """Initialize Whisper-based speech recognizer.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
            timeout: Maximum time to wait for speech to start (seconds)
            phrase_timeout: Maximum pause between words before considering
                          speech complete (seconds)
        """
        self.model_size = model_size
        self.timeout = timeout
        self.phrase_timeout = phrase_timeout
        
        # State management
        self._paused = False
        self._lock = threading.Lock()
        
        # Lazy-loaded components
        self._model = None
        self._pyaudio = None
    
    def _load_model(self):
        """Lazy-load the Whisper model."""
        if self._model is None:
            import whisper
            self._model = whisper.load_model(self.model_size)
        return self._model
    
    def _get_pyaudio(self):
        """Get or create PyAudio instance."""
        if self._pyaudio is None:
            import pyaudio
            self._pyaudio = pyaudio.PyAudio()
        return self._pyaudio
    
    def _check_microphone_available(self) -> bool:
        """Check if a microphone is available.
        
        Returns:
            True if a microphone is available, False otherwise
        """
        try:
            pa = self._get_pyaudio()
            # Try to get default input device info
            device_info = pa.get_default_input_device_info()
            return device_info is not None
        except Exception:
            return False
    
    def _record_audio(self) -> Optional[np.ndarray]:
        """Record audio from the microphone until silence is detected.
        
        Returns:
            NumPy array of audio data, or None if no speech detected
            
        Raises:
            MicrophoneUnavailableError: If microphone cannot be accessed
        """
        import pyaudio
        
        pa = self._get_pyaudio()
        
        # Check microphone availability
        if not self._check_microphone_available():
            raise MicrophoneUnavailableError(
                "No microphone available. Please check your audio input device."
            )
        
        try:
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=self.CHANNELS,
                rate=self.SAMPLE_RATE,
                input=True,
                frames_per_buffer=self.CHUNK_SIZE,
            )
        except Exception as e:
            raise MicrophoneUnavailableError(
                f"Failed to open microphone: {e}"
            )
        
        frames = []
        silence_chunks = 0
        speech_detected = False
        timeout_chunks = int(self.timeout * self.SAMPLE_RATE / self.CHUNK_SIZE)
        phrase_timeout_chunks = int(self.phrase_timeout * self.SAMPLE_RATE / self.CHUNK_SIZE)
        chunks_recorded = 0
        
        # Energy threshold for speech detection (adjustable)
        energy_threshold = 300
        
        try:
            while True:
                # Check if paused
                with self._lock:
                    if self._paused:
                        break
                
                try:
                    data = stream.read(self.CHUNK_SIZE, exception_on_overflow=False)
                except Exception as e:
                    raise SpeechRecognitionError(f"Error reading audio: {e}")
                
                # Convert to numpy array for energy calculation
                audio_chunk = np.frombuffer(data, dtype=np.int16)
                energy = np.abs(audio_chunk).mean()
                
                chunks_recorded += 1
                
                if energy > energy_threshold:
                    # Speech detected
                    speech_detected = True
                    silence_chunks = 0
                    frames.append(data)
                elif speech_detected:
                    # We had speech, now checking for end of phrase
                    frames.append(data)
                    silence_chunks += 1
                    
                    if silence_chunks >= phrase_timeout_chunks:
                        # End of phrase detected
                        break
                else:
                    # No speech yet, check timeout
                    if chunks_recorded >= timeout_chunks:
                        # Timeout without speech - return None (Requirement 1.5)
                        return None
        finally:
            stream.stop_stream()
            stream.close()
        
        if not frames:
            return None
        
        # Convert frames to numpy array
        audio_data = np.frombuffer(b''.join(frames), dtype=np.int16)
        # Normalize to float32 in range [-1, 1] as expected by Whisper
        audio_float = audio_data.astype(np.float32) / 32768.0
        
        return audio_float
    
    def listen(self) -> Optional[str]:
        """Listen for speech and return transcribed text.
        
        This method captures audio from the microphone, detects speech,
        and transcribes it using the Whisper model.
        
        Returns:
            Transcribed text if speech was detected, None if no speech
            was detected within the timeout period.
            
        Raises:
            SpeechRecognitionError: If transcription fails
            MicrophoneUnavailableError: If microphone cannot be accessed
        """
        # Check if paused
        with self._lock:
            if self._paused:
                return None
        
        # Record audio
        audio_data = self._record_audio()
        
        if audio_data is None:
            return None
        
        # Transcribe using Whisper
        try:
            model = self._load_model()
            result = model.transcribe(
                audio_data,
                language="en",
                fp16=False,  # Use FP32 for CPU compatibility
            )
            
            text = result.get("text", "").strip()
            return text if text else None
            
        except Exception as e:
            raise SpeechRecognitionError(f"Transcription failed: {e}")
    
    def pause(self) -> None:
        """Pause listening for speech.
        
        Sets the paused flag to stop audio capture during speech output.
        """
        with self._lock:
            self._paused = True
    
    def resume(self) -> None:
        """Resume listening after a pause.
        
        Clears the paused flag to resume audio capture.
        """
        with self._lock:
            self._paused = False
    
    def cleanup(self) -> None:
        """Clean up resources.
        
        Terminates the PyAudio instance and releases resources.
        """
        if self._pyaudio is not None:
            self._pyaudio.terminate()
            self._pyaudio = None
