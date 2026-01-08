"""LangGraph Deterministic Voice Agent for Cat.

This module provides a voice agent using LangGraph's StateGraph
with a deterministic flow: listen → analyze → respond/exit → speak → loop
"""

import signal
import threading
from typing import TypedDict, Literal, Optional

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

from cat.src.voice.config import AssistantConfig, TTSBackend
from cat.src.voice.speech_recognizer import WhisperSpeechRecognizer
from cat.src.voice.speech_synthesizer import (
    Pyttsx3Synthesizer,
    PiperSynthesizer,
    SpeechSynthesisError,
)
from cat.src.ui.animator import CatAnimator


class AgentState(TypedDict):
    """State for the voice agent graph."""
    user_input: str      # Transcribed speech from user
    response: str        # AI-generated response to speak
    intent: str          # "conversational", "exit", or "silence"


class VoiceAgent:
    """LangGraph deterministic voice agent.
    
    Graph flow:
        listen → analyze → [conversational] → respond → speak → listen
                        → [exit] → goodbye → END
                        → [silence] → listen (skip processing)
    """
    
    def __init__(
        self, 
        config: Optional[AssistantConfig] = None,
        show_cat: bool = False,
        assets_dir: Optional[str] = None,
    ) -> None:
        """Initialize the voice agent.
        
        Args:
            config: Configuration for the agent.
            show_cat: Whether to show the animated cat window.
            assets_dir: Directory containing cat sprite images.
        """
        self.config = config or AssistantConfig()
        self._running = False
        self._show_cat = show_cat
        self._original_sigint_handler = None
        self._original_sigterm_handler = None
        
        # Initialize components
        self._recognizer = self._create_recognizer()
        self._synthesizer = self._create_synthesizer()
        
        # Initialize animator if enabled
        self._animator: Optional[CatAnimator] = None
        if self._show_cat:
            self._animator = CatAnimator(assets_dir=assets_dir)
            self._synthesizer.set_amplitude_callback(self._animator.set_amplitude)
        
        # Create the LLM
        self._llm = ChatOllama(
            model=self.config.ai_model,
            base_url=self.config.ollama_base_url,
            temperature=self.config.ai_temperature,
        )
        
        # Build the graph
        self._graph = self._build_graph()
    
    def _create_recognizer(self) -> WhisperSpeechRecognizer:
        """Create speech recognizer from configuration."""
        return WhisperSpeechRecognizer(
            model_size=self.config.whisper_model.value,
            timeout=self.config.listen_timeout,
            phrase_timeout=self.config.phrase_timeout,
        )
    
    def _create_synthesizer(self):
        """Create speech synthesizer from configuration."""
        if self.config.tts_backend == TTSBackend.PIPER:
            if self.config.piper_model_path:
                try:
                    return PiperSynthesizer(model_path=self.config.piper_model_path)
                except SpeechSynthesisError as e:
                    print(f"Warning: Failed to load Piper TTS ({e}). Falling back to pyttsx3.")
            else:
                print("Warning: Piper TTS selected but no model path provided. Falling back to pyttsx3.")
        
        return Pyttsx3Synthesizer(
            rate=self.config.speech_rate,
            volume=self.config.speech_volume,
        )
    
    # ==================== Node Functions ====================
    
    def _listen_node(self, state: AgentState) -> AgentState:
        """Listen for user speech."""
        print("[Listen] Waiting for speech...")
        try:
            text = self._recognizer.listen()
            if text:
                print(f"[Listen] Heard: {text}")
                return {"user_input": text, "response": "", "intent": ""}
            else:
                print("[Listen] No speech detected")
                return {"user_input": "", "response": "", "intent": "silence"}
        except Exception as e:
            print(f"[Listen] Error: {e}")
            return {"user_input": "", "response": "", "intent": "silence"}
    
    def _analyze_node(self, state: AgentState) -> AgentState:
        """Analyze user input to determine intent."""
        user_input = state.get("user_input", "")
        
        # Skip if silence
        if not user_input or state.get("intent") == "silence":
            return state
        
        print("[Analyze] Classifying intent...")
        
        # Use LLM to classify intent
        prompt = f"""Classify the user's intent as either "exit" or "conversational".

User said: "{user_input}"

Rules:
- "exit" = user wants to end the conversation (goodbye, quit, exit, stop, bye, see you, etc.)
- "conversational" = anything else (questions, statements, requests, etc.)

Respond with ONLY one word: either "exit" or "conversational"."""

        try:
            response = self._llm.invoke(prompt)
            intent = response.content.strip().lower()
            
            # Normalize the response
            if "exit" in intent:
                intent = "exit"
            else:
                intent = "conversational"
            
            print(f"[Analyze] Intent: {intent}")
            return {**state, "intent": intent}
        except Exception as e:
            print(f"[Analyze] Error: {e}, defaulting to conversational")
            return {**state, "intent": "conversational"}
    
    def _respond_node(self, state: AgentState) -> AgentState:
        """Generate a conversational response."""
        user_input = state.get("user_input", "")
        
        print("[Respond] Generating response...")
        
        prompt = f"""You are Cat, a helpful voice assistant. Keep responses concise and conversational (this is voice, not text).

User: {user_input}

Respond naturally and helpfully in 1-2 sentences."""

        try:
            response = self._llm.invoke(prompt)
            ai_response = response.content.strip()
            print(f"[Respond] Response: {ai_response}")
            return {**state, "response": ai_response}
        except Exception as e:
            print(f"[Respond] Error: {e}")
            return {**state, "response": "Sorry, I had trouble processing that."}
    
    def _speak_node(self, state: AgentState) -> AgentState:
        """Speak the response."""
        response = state.get("response", "")
        
        if response:
            print(f"[Speak] Speaking: {response}")
            try:
                self._recognizer.pause()
                self._synthesizer.speak(response)
                self._recognizer.resume()
            except Exception as e:
                print(f"[Speak] Error: {e}")
                self._recognizer.resume()
        
        return state
    
    def _goodbye_node(self, state: AgentState) -> AgentState:
        """Say goodbye and signal exit."""
        print("[Goodbye] Ending conversation...")
        goodbye_msg = "Goodbye! Have a great day!"
        
        try:
            self._recognizer.pause()
            self._synthesizer.speak(goodbye_msg)
        except Exception as e:
            print(f"[Goodbye] Error speaking: {e}")
        
        self._running = False
        return {**state, "response": goodbye_msg}
    
    # ==================== Router Function ====================
    
    def _route_by_intent(self, state: AgentState) -> str:
        """Route based on analyzed intent."""
        intent = state.get("intent", "")
        
        if intent == "silence":
            return "listen"  # Loop back to listen
        elif intent == "exit":
            return "goodbye"
        else:
            return "respond"
    
    # ==================== Graph Building ====================
    
    def _build_graph(self) -> StateGraph:
        """Build the deterministic state graph."""
        graph = StateGraph(AgentState)
        
        # Add nodes
        graph.add_node("listen", self._listen_node)
        graph.add_node("analyze", self._analyze_node)
        graph.add_node("respond", self._respond_node)
        graph.add_node("speak", self._speak_node)
        graph.add_node("goodbye", self._goodbye_node)
        
        # Set entry point
        graph.set_entry_point("listen")
        
        # Add edges
        graph.add_edge("listen", "analyze")
        graph.add_conditional_edges(
            "analyze",
            self._route_by_intent,
            {
                "respond": "respond",
                "goodbye": "goodbye",
                "listen": "listen",  # For silence, loop back
            }
        )
        graph.add_edge("respond", "speak")
        graph.add_edge("speak", "listen")
        graph.add_edge("goodbye", END)
        
        return graph.compile()
    
    # ==================== Signal Handlers ====================
    
    def _setup_signal_handlers(self) -> None:
        """Set up signal handlers for graceful shutdown."""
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
        """Handle shutdown signals."""
        print("\nReceived shutdown signal. Stopping...")
        self.stop()
    
    # ==================== Main Run Loop ====================
    
    def run(self) -> None:
        """Run the voice agent graph.
        
        If show_cat is enabled, pygame runs in main thread and agent
        logic runs in a background thread (required for macOS).
        """
        self._running = True
        self._setup_signal_handlers()
        
        print("Cat Voice Agent started (Graph mode).", flush=True)
        print("Say 'exit', 'quit', 'goodbye', or 'stop' to terminate.", flush=True)
        print(flush=True)
        
        if self._animator:
            # Run agent logic in background thread, pygame in main thread
            agent_thread = threading.Thread(target=self._run_agent_loop, daemon=True)
            agent_thread.start()
            
            try:
                # This blocks until animator stops
                self._animator.run_main_loop()
            finally:
                self._running = False
                self._cleanup()
        else:
            # No animator, run agent directly
            try:
                self._run_agent_loop()
            finally:
                self._cleanup()
    
    def _run_agent_loop(self) -> None:
        """Run the agent graph loop (can run in background thread)."""
        state: AgentState = {"user_input": "", "response": "", "intent": ""}
        
        while self._running:
            try:
                for step in self._graph.stream(state):
                    if not self._running:
                        break
                
                if self._running:
                    state = {"user_input": "", "response": "", "intent": ""}
                    
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Agent error: {e}", flush=True)
                import traceback
                traceback.print_exc()
                continue
        
        # Signal animator to stop if running
        if self._animator:
            self._animator.stop()
    
    def stop(self) -> None:
        """Signal the agent to stop gracefully."""
        self._running = False
    
    def _cleanup(self) -> None:
        """Clean up resources."""
        self._running = False
        self._restore_signal_handlers()
        
        # Stop animator
        if self._animator:
            self._animator.stop()
        
        if hasattr(self._recognizer, 'cleanup'):
            self._recognizer.cleanup()
        
        if self._synthesizer:
            self._synthesizer.stop()
        
        print("Voice agent stopped.")
