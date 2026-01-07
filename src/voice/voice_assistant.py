"""VoiceAssistant orchestrator for the Jarvis Voice Assistant.

This module contains the main VoiceAssistant class that coordinates
speech recognition, AI processing, and speech synthesis components
to provide a continuous voice interaction loop.
"""

import signal
import sys
from typing import Optional

from jarvis.src.voice.config import AssistantConfig, TTSBackend
from jarvis.src.voice.exceptions import (
    VoiceAssistantError,
    SpeechRecognitionError,
    MicrophoneUnavailableError,
    AIProcessingError,
    SpeechSynthesisError,
)
from jarvis.src.voice.ai_processor import AIProcessor, LangChainOllamaProcessor
from jarvis.src.voice.speech_recognizer import SpeechRecognizer, WhisperSpeechRecognizer
from jarvis.src.voice.speech_synthesizer import SpeechSynthesizer, Pyttsx3Synthesizer, PiperSynthesizer


class VoiceAssistant:
    """Main orchestrator for the voice assistant application.
    
    This class coordinates all components of the voice assistant:
    - Speech recognition (Whisper)
    - AI processing (LangChain Ollama)
    - Speech synthesis (pyttsx3)
    
    It manages the main listening loop and handles graceful shutdown
    on exit commands or keyboard interrupts.
    
    Requirements:
        - 1.1: Begin listening immediately when started
        - 4.1: Run in continuous loop until terminated
        - 4.3: Handle keyboard interrupt gracefully
        - 4.4: Release all audio resources on termination
    
    Attributes:
        config: Configuration for the voice assistant
        recognizer: Speech recognition component
        processor: AI processing component
        synthesizer: Speech synthesis component
    """
    
    def __init__(
        self,
        config: Optional[AssistantConfig] = None,
        recognizer: Optional[SpeechRecognizer] = None,
        processor: Optional[AIProcessor] = None,
        synthesizer: Optional[SpeechSynthesizer] = None,
    ) -> None:
        """Initialize the voice assistant with configuration.
        
        Args:
            config: Configuration for the assistant. Uses defaults if None.
            recognizer: Optional custom speech recognizer. Created from config if None.
            processor: Optional custom AI processor. Created from config if None.
            synthesizer: Optional custom speech synthesizer. Created from config if None.
        """
        self.config = config or AssistantConfig()
        self._running = False
        self._original_sigint_handler = None
        self._original_sigterm_handler = None
        
        # Initialize components (allow dependency injection for testing)
        self.recognizer = recognizer or self._create_recognizer()
        self.processor = processor or self._create_processor()
        self.synthesizer = synthesizer or self._create_synthesizer()
    
    def _create_recognizer(self) -> SpeechRecognizer:
        """Create speech recognizer from configuration."""
        return WhisperSpeechRecognizer(
            model_size=self.config.whisper_model.value,
            timeout=self.config.listen_timeout,
            phrase_timeout=self.config.phrase_timeout,
        )
    
    def _create_processor(self) -> AIProcessor:
        """Create AI processor from configuration."""
        return LangChainOllamaProcessor(
            model=self.config.ai_model,
            base_url=self.config.ollama_base_url,
            temperature=self.config.ai_temperature,
            system_prompt=self.config.system_prompt,
        )
    
    def _create_synthesizer(self) -> SpeechSynthesizer:
        """Create speech synthesizer from configuration.
        
        Returns the appropriate synthesizer based on tts_backend config.
        Falls back to pyttsx3 if Piper model is not available.
        """
        if self.config.tts_backend == TTSBackend.PIPER:
            if self.config.piper_model_path:
                try:
                    return PiperSynthesizer(model_path=self.config.piper_model_path)
                except SpeechSynthesisError as e:
                    print(f"Warning: Failed to load Piper TTS ({e}). Falling back to pyttsx3.")
            else:
                print("Warning: Piper TTS selected but no model path provided. Falling back to pyttsx3.")
        
        # Default to pyttsx3
        return Pyttsx3Synthesizer(
            rate=self.config.speech_rate,
            volume=self.config.speech_volume,
        )
    
    def _setup_signal_handlers(self) -> None:
        """Set up signal handlers for graceful shutdown.
        
        Captures SIGINT (Ctrl+C) and SIGTERM to allow clean shutdown.
        """
        self._original_sigint_handler = signal.getsignal(signal.SIGINT)
        self._original_sigterm_handler = signal.getsignal(signal.SIGTERM)
        
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _restore_signal_handlers(self) -> None:
        """Restore original signal handlers."""
        if self._original_sigint_handler is not None:
            signal.signal(signal.SIGINT, self._original_sigint_handler)
        if self._original_sigterm_handler is not None:
            signal.signal(signal.SIGTERM, self._original_sigterm_handler)
    
    def _signal_handler(self, signum: int, frame) -> None:
        """Handle shutdown signals.
        
        Args:
            signum: Signal number received
            frame: Current stack frame
        """
        print("\nReceived shutdown signal. Stopping...")
        self.stop()

    def _handle_input(self, text: str) -> Optional[str]:
        """Process user input and return response.
        
        Checks for exit commands (case-insensitive) and processes
        non-exit input through the AI processor.
        
        Args:
            text: The user's input text
            
        Returns:
            Response string for non-exit input, None for exit commands
            
        Requirements:
            - 4.2: Detect exit commands and signal termination
        """
        if not text:
            return None
        
        # Check for exit commands (case-insensitive)
        text_lower = text.lower().strip()
        for exit_cmd in self.config.exit_commands:
            if exit_cmd.lower() in text_lower:
                return None
        
        # Process through AI
        try:
            response = self.processor.process(text)
            return response
        except AIProcessingError as e:
            # Return error message to be spoken
            return f"I'm sorry, I encountered an error processing your request: {e}"
    
    def run(self) -> None:
        """Start the main listening loop.
        
        This method blocks until the assistant is stopped via exit command
        or keyboard interrupt. It implements the continuous listen → process → speak cycle.
        
        Requirements:
            - 1.1: Begin listening immediately
            - 3.3: Pause recognizer during speech synthesis
            - 3.4: Resume recognizer after speech completes
            - 4.1: Run in continuous loop until terminated
            - 5.1: Provide feedback when entering listening state
            - 5.2: Indicate processing status
        """
        self._running = True
        self._setup_signal_handlers()
        
        print("Jarvis Voice Assistant started. Say 'exit', 'quit', 'goodbye', or 'stop' to terminate.")
        print("Listening...")
        
        try:
            while self._running:
                try:
                    # Listen for speech (Requirement 1.1, 1.2)
                    text = self.recognizer.listen()
                    
                    if text is None:
                        # No speech detected, continue listening (Requirement 1.5)
                        continue
                    
                    print(f"You said: {text}")
                    
                    # Process input (Requirement 5.2)
                    print("Processing...")
                    response = self._handle_input(text)
                    
                    if response is None:
                        # Exit command detected (Requirement 4.2)
                        print("Goodbye!")
                        self.synthesizer.speak("Goodbye!")
                        break
                    
                    print(f"Jarvis: {response}")
                    
                    # Pause recognizer during speech (Requirement 3.3)
                    self.recognizer.pause()
                    
                    try:
                        # Speak response (Requirement 3.1, 3.2)
                        self.synthesizer.speak(response)
                    finally:
                        # Resume recognizer after speech (Requirement 3.4)
                        self.recognizer.resume()
                    
                    # Feedback for listening state (Requirement 5.1)
                    print("Listening...")
                    
                except MicrophoneUnavailableError as e:
                    # Microphone error - exit gracefully (Requirement 1.4)
                    print(f"Microphone error: {e}")
                    self.synthesizer.speak("I cannot access the microphone. Please check your audio settings.")
                    break
                    
                except SpeechRecognitionError as e:
                    # Speech recognition error - log and continue (Error handling)
                    print(f"Speech recognition error: {e}")
                    continue
                    
                except SpeechSynthesisError as e:
                    # Speech synthesis error - log and continue (Error handling)
                    print(f"Speech synthesis error: {e}")
                    continue
                    
                except VoiceAssistantError as e:
                    # General error - log and continue
                    print(f"Error: {e}")
                    continue
                    
        finally:
            self._cleanup()
    
    def stop(self) -> None:
        """Signal the assistant to stop gracefully.
        
        This method sets the running flag to False, which will cause
        the main loop to exit on the next iteration.
        
        Requirements:
            - 4.2: Allow graceful termination
        """
        self._running = False
    
    def _cleanup(self) -> None:
        """Clean up resources and restore signal handlers.
        
        Releases audio resources and restores original signal handlers.
        
        Requirements:
            - 4.4: Release all audio resources properly
        """
        self._running = False
        
        # Restore signal handlers
        self._restore_signal_handlers()
        
        # Clean up recognizer resources
        if hasattr(self.recognizer, 'cleanup'):
            self.recognizer.cleanup()
        
        # Stop any ongoing speech
        if self.synthesizer:
            self.synthesizer.stop()
        
        print("Voice assistant stopped.")
