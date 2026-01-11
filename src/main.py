#!/usr/bin/env python3
"""Main entry point for the Cat Voice Assistant.

This module provides a CLI interface to configure and run the voice assistant.
It parses command-line arguments, creates the configuration, and starts the
voice assistant main loop.

Requirements:
    - 1.1: Begin listening immediately when started
    - 4.1: Run in continuous loop until terminated
    - 4.3: Handle keyboard interrupt gracefully

Usage:
    python -m cat.src.main [options]
    
Examples:
    # Run with defaults
    python -m cat.src.main
    
    # Use a smaller Whisper model for faster recognition
    python -m cat.src.main --whisper-model tiny
    
    # Use a different Ollama model
    python -m cat.src.main --ai-model mistral
    
    # Adjust speech rate
    python -m cat.src.main --speech-rate 180
"""

import argparse
import sys
from typing import Optional

from cat.src.voice.config import AssistantConfig, WhisperModelSize, TTSBackend
from cat.src.voice.voice_assistant import VoiceAssistant
from cat.src.voice.agent import VoiceAgent


def parse_args(args: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.
    
    Args:
        args: Command-line arguments to parse. Uses sys.argv if None.
        
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        prog="cat",
        description="Cat Voice Assistant - A continuous speech-to-speech AI assistant",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Speech recognition settings
    speech_group = parser.add_argument_group("Speech Recognition")
    speech_group.add_argument(
        "--whisper-model",
        type=str,
        choices=["tiny", "base", "small", "medium", "large"],
        default="base",
        help="Whisper model size for speech recognition",
    )
    speech_group.add_argument(
        "--listen-timeout",
        type=float,
        default=5.0,
        help="Maximum time to wait for speech to start (seconds)",
    )
    speech_group.add_argument(
        "--phrase-timeout",
        type=float,
        default=3.0,
        help="Maximum pause between words before considering speech complete (seconds)",
    )

    # AI settings
    ai_group = parser.add_argument_group("AI Processing")
    ai_group.add_argument(
        "--ai-model",
        type=str,
        default="llama3.1",
        help="Ollama model name for AI processing",
    )
    ai_group.add_argument(
        "--ollama-url",
        type=str,
        default="http://localhost:11434",
        help="Ollama server URL",
    )
    ai_group.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="AI response temperature (0.0-1.0)",
    )
    ai_group.add_argument(
        "--system-prompt",
        type=str,
        default="You are Cat, a helpful voice assistant. Keep responses concise and conversational.",
        help="System prompt for the AI assistant",
    )
    
    # TTS settings
    tts_group = parser.add_argument_group("Text-to-Speech")
    tts_group.add_argument(
        "--tts-backend",
        type=str,
        choices=["pyttsx3", "piper"],
        default="pyttsx3",
        help="TTS backend (pyttsx3=basic offline, piper=neural quality)",
    )
    tts_group.add_argument(
        "--piper-model",
        type=str,
        default=None,
        help="Path to Piper .onnx voice model (required if --tts-backend=piper)",
    )
    tts_group.add_argument(
        "--speech-rate",
        type=int,
        default=150,
        help="Speech rate in words per minute (pyttsx3 only)",
    )
    tts_group.add_argument(
        "--speech-volume",
        type=float,
        default=1.0,
        help="Speech volume (0.0-1.0, pyttsx3 only)",
    )
    
    # Agent mode settings
    agent_group = parser.add_argument_group("Agent Mode")
    agent_group.add_argument(
        "--agent-mode",
        action="store_true",
        help="Run as LangGraph ReAct agent with listen/speak tools",
    )
    agent_group.add_argument(
        "--show-cat",
        action="store_true",
        help="Show animated cat window that speaks with audio",
    )
    agent_group.add_argument(
        "--assets-dir",
        type=str,
        default=None,
        help="Directory containing cat sprite images (optional)",
    )
    agent_group.add_argument(
        "--enable-vision",
        action="store_true",
        help="Enable vision capabilities (webcam object detection)",
    )
    agent_group.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera device index for vision (default: 0)",
    )
    
    return parser.parse_args(args)


def create_config_from_args(args: argparse.Namespace) -> AssistantConfig:
    """Create AssistantConfig from parsed command-line arguments.
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        AssistantConfig instance with values from arguments
        
    Raises:
        ValueError: If any configuration value is invalid
    """
    # Map string to WhisperModelSize enum
    whisper_model_map = {
        "tiny": WhisperModelSize.TINY,
        "base": WhisperModelSize.BASE,
        "small": WhisperModelSize.SMALL,
        "medium": WhisperModelSize.MEDIUM,
        "large": WhisperModelSize.LARGE,
    }
    
    # Map string to TTSBackend enum
    tts_backend_map = {
        "pyttsx3": TTSBackend.PYTTSX3,
        "piper": TTSBackend.PIPER,
    }
    
    return AssistantConfig(
        whisper_model=whisper_model_map[args.whisper_model],
        listen_timeout=args.listen_timeout,
        phrase_timeout=args.phrase_timeout,
        ai_model=args.ai_model,
        ollama_base_url=args.ollama_url,
        ai_temperature=args.temperature,
        system_prompt=args.system_prompt,
        tts_backend=tts_backend_map[args.tts_backend],
        piper_model_path=args.piper_model,
        speech_rate=args.speech_rate,
        speech_volume=args.speech_volume,
        agent_mode=args.agent_mode,
        enable_vision=args.enable_vision,
        camera_index=args.camera_index,
    )


def main(args: Optional[list[str]] = None) -> int:
    """Main entry point for the Cat Voice Assistant.
    
    Parses command-line arguments, creates configuration, and runs
    the voice assistant. Handles keyboard interrupts gracefully.
    
    Args:
        args: Command-line arguments to parse. Uses sys.argv if None.
        
    Returns:
        Exit code (0 for success, 1 for error)
        
    Requirements:
        - 1.1: Begin listening immediately when started
        - 4.1: Run in continuous loop until terminated
        - 4.3: Handle keyboard interrupt gracefully
    """
    try:
        # Parse command-line arguments
        parsed_args = parse_args(args)
        
        # Create configuration from arguments
        config = create_config_from_args(parsed_args)
        
        print("=" * 50)
        print("  Cat Voice Assistant")
        print("=" * 50)
        print(f"  Whisper Model: {config.whisper_model.value}")
        print(f"  AI Model: {config.ai_model}")
        print(f"  Ollama URL: {config.ollama_base_url}")
        print(f"  TTS Backend: {config.tts_backend.value}")
        if config.tts_backend == TTSBackend.PIPER and config.piper_model_path:
            print(f"  Piper Model: {config.piper_model_path}")
        print(f"  Mode: {'Agent (ReAct)' if config.agent_mode else 'Classic'}")
        print("=" * 50)
        print()
        
        # Run the appropriate mode
        if config.agent_mode:
            agent = VoiceAgent(
                config=config,
                show_cat=parsed_args.show_cat,
                assets_dir=parsed_args.assets_dir,
            )
            agent.run()
        else:
            assistant = VoiceAssistant(config=config)
            assistant.run()
        
        return 0
        
    except KeyboardInterrupt:
        # Handle Ctrl+C gracefully (Requirement 4.3)
        print("\nInterrupted by user. Goodbye!")
        return 0
        
    except ValueError as e:
        # Configuration validation error
        print(f"Configuration error: {e}", file=sys.stderr)
        return 1
        
    except Exception as e:
        # Unexpected error
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
