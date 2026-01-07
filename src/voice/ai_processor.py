"""AI Processor module for the Jarvis Voice Assistant.

This module defines the abstract base class for AI processors and
the LangChain Ollama implementation for response generation.
"""

from abc import ABC, abstractmethod

from langchain_ollama import ChatOllama
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

from jarvis.src.voice.exceptions import AIProcessingError


class AIProcessor(ABC):
    """Abstract base class for AI response generation.
    
    This class defines the interface for AI processors that generate
    responses to user input. Implementations should handle conversation
    context and error handling appropriately.
    """
    
    @abstractmethod
    def process(self, user_input: str) -> str:
        """Process user input and generate a response.
        
        Args:
            user_input: The text input from the user
            
        Returns:
            The generated response text
            
        Raises:
            AIProcessingError: When AI processing fails
        """
        pass
    
    @abstractmethod
    def reset_context(self) -> None:
        """Clear conversation history/context.
        
        This method should reset any stored conversation state,
        allowing for a fresh conversation to begin.
        """
        pass


class LangChainOllamaProcessor(AIProcessor):
    """AI processor using LangChain's ChatOllama integration.
    
    Uses langchain-ollama package for local LLM inference.
    Supports models like llama3.1, mistral, gemma, etc.
    
    Maintains conversation history using LangChain message types
    for multi-turn conversations.
    
    Attributes:
        llm: The ChatOllama instance for LLM inference
        system_prompt: Optional system prompt for assistant behavior
        messages: List of conversation messages
    """
    
    def __init__(
        self,
        model: str = "gpt-oss:120b-cloud",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
        system_prompt: str | None = None,
    ) -> None:
        """Initialize the LangChain Ollama processor.
        
        Args:
            model: Ollama model name (e.g., "llama3.1", "mistral", "gemma")
            base_url: Ollama server URL
            temperature: Response creativity (0.0-1.0)
            system_prompt: Optional system prompt for assistant behavior
        """
        self.llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )
        self.system_prompt = system_prompt
        self.messages: list[BaseMessage] = []
        
        if system_prompt:
            self.messages.append(SystemMessage(content=system_prompt))
    
    def process(self, user_input: str) -> str:
        """Process user input using ChatOllama and return response.
        
        Maintains conversation context for multi-turn conversations.
        Uses LangChain message types for conversation history.
        
        Args:
            user_input: The text input from the user
            
        Returns:
            The generated response text
            
        Raises:
            AIProcessingError: When Ollama is unavailable or processing fails
        """
        if not user_input or not user_input.strip():
            raise AIProcessingError("User input cannot be empty")
        
        try:
            self.messages.append(HumanMessage(content=user_input))
            response = self.llm.invoke(self.messages)
            self.messages.append(response)
            return response.content
        except Exception as e:
            # Remove the user message if processing failed
            if self.messages and isinstance(self.messages[-1], HumanMessage):
                self.messages.pop()
            raise AIProcessingError(f"AI processing failed: {e}") from e
    
    def reset_context(self) -> None:
        """Clear conversation history, keeping system prompt if set."""
        self.messages = []
        if self.system_prompt:
            self.messages.append(SystemMessage(content=self.system_prompt))
