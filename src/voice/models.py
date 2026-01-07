"""Data models for the Jarvis Voice Assistant.

This module defines the data models used throughout the voice assistant,
using LangChain's message types for seamless integration with ChatOllama.
"""

from dataclasses import dataclass, field
from typing import Literal

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)


# Type alias for message roles
MessageRole = Literal["user", "assistant", "system"]


def create_message(role: MessageRole, content: str) -> BaseMessage:
    """Create a LangChain message based on role.
    
    Args:
        role: The role of the message sender ('user', 'assistant', or 'system')
        content: The text content of the message
        
    Returns:
        Appropriate LangChain message type
    """
    if role == "user":
        return HumanMessage(content=content)
    elif role == "assistant":
        return AIMessage(content=content)
    elif role == "system":
        return SystemMessage(content=content)
    else:
        raise ValueError(f"Unknown role: {role}")


@dataclass
class ConversationContext:
    """Maintains conversation history for context-aware responses.
    
    This class manages a list of LangChain messages, automatically trimming
    older messages when the history exceeds the maximum limit.
    Uses LangChain message types for direct compatibility with ChatOllama.
    
    Attributes:
        messages: List of LangChain messages in the conversation
        max_history: Maximum number of messages to retain
    """
    messages: list[BaseMessage] = field(default_factory=list)
    max_history: int = 10
    
    def add_message(self, role: MessageRole, content: str) -> None:
        """Add a message and trim history if needed.
        
        Args:
            role: The role of the message sender ('user', 'assistant', 'system')
            content: The text content of the message
        """
        self.messages.append(create_message(role, content))
        # Trim oldest messages if we exceed max_history
        if len(self.messages) > self.max_history:
            self.messages = self.messages[-self.max_history:]
    
    def get_context(self) -> list[BaseMessage]:
        """Get messages for LangChain API.
        
        Returns:
            List of LangChain BaseMessage objects
        """
        return self.messages.copy()
    
    def clear(self) -> None:
        """Clear conversation history."""
        self.messages = []
