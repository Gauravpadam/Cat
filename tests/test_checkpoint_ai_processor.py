"""Checkpoint tests to verify AI processor and related components work correctly.

These tests verify the core functionality implemented in tasks 1-3:
- Exception hierarchy
- ConversationContext data model
- AIProcessor abstract class and LangChainOllamaProcessor
- Configuration validation
"""

import pytest
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Test imports work correctly
from jarvis.src.voice.exceptions import (
    VoiceAssistantError,
    SpeechRecognitionError,
    AIProcessingError,
    SpeechSynthesisError,
    MicrophoneUnavailableError,
)
from jarvis.src.voice.models import ConversationContext, create_message
from jarvis.src.voice.config import AssistantConfig, WhisperModelSize, AIBackend
from jarvis.src.voice.ai_processor import AIProcessor, LangChainOllamaProcessor


class TestExceptionHierarchy:
    """Test the custom exception hierarchy."""
    
    def test_voice_assistant_error_is_base(self):
        """VoiceAssistantError should be the base exception."""
        error = VoiceAssistantError("test")
        assert isinstance(error, Exception)
    
    def test_speech_recognition_error_inherits_from_base(self):
        """SpeechRecognitionError should inherit from VoiceAssistantError."""
        error = SpeechRecognitionError("test")
        assert isinstance(error, VoiceAssistantError)
    
    def test_microphone_unavailable_inherits_from_speech_recognition(self):
        """MicrophoneUnavailableError should inherit from SpeechRecognitionError."""
        error = MicrophoneUnavailableError("test")
        assert isinstance(error, SpeechRecognitionError)
        assert isinstance(error, VoiceAssistantError)
    
    def test_ai_processing_error_inherits_from_base(self):
        """AIProcessingError should inherit from VoiceAssistantError."""
        error = AIProcessingError("test")
        assert isinstance(error, VoiceAssistantError)
    
    def test_speech_synthesis_error_inherits_from_base(self):
        """SpeechSynthesisError should inherit from VoiceAssistantError."""
        error = SpeechSynthesisError("test")
        assert isinstance(error, VoiceAssistantError)


class TestConversationContext:
    """Test the ConversationContext data model."""
    
    def test_empty_context_on_init(self):
        """New context should have empty messages."""
        ctx = ConversationContext()
        assert len(ctx.messages) == 0
    
    def test_add_user_message(self):
        """Adding a user message should create HumanMessage."""
        ctx = ConversationContext()
        ctx.add_message("user", "Hello")
        assert len(ctx.messages) == 1
        assert isinstance(ctx.messages[0], HumanMessage)
        assert ctx.messages[0].content == "Hello"
    
    def test_add_assistant_message(self):
        """Adding an assistant message should create AIMessage."""
        ctx = ConversationContext()
        ctx.add_message("assistant", "Hi there")
        assert len(ctx.messages) == 1
        assert isinstance(ctx.messages[0], AIMessage)
    
    def test_add_system_message(self):
        """Adding a system message should create SystemMessage."""
        ctx = ConversationContext()
        ctx.add_message("system", "You are helpful")
        assert len(ctx.messages) == 1
        assert isinstance(ctx.messages[0], SystemMessage)
    
    def test_messages_maintain_order(self):
        """Messages should be maintained in insertion order."""
        ctx = ConversationContext()
        ctx.add_message("user", "First")
        ctx.add_message("assistant", "Second")
        ctx.add_message("user", "Third")
        
        assert len(ctx.messages) == 3
        assert ctx.messages[0].content == "First"
        assert ctx.messages[1].content == "Second"
        assert ctx.messages[2].content == "Third"
    
    def test_max_history_trimming(self):
        """Context should trim oldest messages when exceeding max_history."""
        ctx = ConversationContext(max_history=3)
        ctx.add_message("user", "One")
        ctx.add_message("assistant", "Two")
        ctx.add_message("user", "Three")
        ctx.add_message("assistant", "Four")
        
        assert len(ctx.messages) == 3
        # Oldest message should be removed
        assert ctx.messages[0].content == "Two"
        assert ctx.messages[1].content == "Three"
        assert ctx.messages[2].content == "Four"
    
    def test_get_context_returns_copy(self):
        """get_context should return a copy of messages."""
        ctx = ConversationContext()
        ctx.add_message("user", "Hello")
        
        messages = ctx.get_context()
        messages.append(HumanMessage(content="Extra"))
        
        # Original should be unchanged
        assert len(ctx.messages) == 1
    
    def test_clear_removes_all_messages(self):
        """clear should remove all messages."""
        ctx = ConversationContext()
        ctx.add_message("user", "Hello")
        ctx.add_message("assistant", "Hi")
        ctx.clear()
        
        assert len(ctx.messages) == 0


class TestCreateMessage:
    """Test the create_message helper function."""
    
    def test_create_user_message(self):
        """create_message with 'user' should return HumanMessage."""
        msg = create_message("user", "Hello")
        assert isinstance(msg, HumanMessage)
        assert msg.content == "Hello"
    
    def test_create_assistant_message(self):
        """create_message with 'assistant' should return AIMessage."""
        msg = create_message("assistant", "Hi")
        assert isinstance(msg, AIMessage)
    
    def test_create_system_message(self):
        """create_message with 'system' should return SystemMessage."""
        msg = create_message("system", "Be helpful")
        assert isinstance(msg, SystemMessage)
    
    def test_invalid_role_raises_error(self):
        """create_message with invalid role should raise ValueError."""
        with pytest.raises(ValueError):
            create_message("invalid", "test")


class TestAssistantConfig:
    """Test the AssistantConfig configuration."""
    
    def test_default_config(self):
        """Default config should have sensible defaults."""
        config = AssistantConfig()
        assert config.whisper_model == WhisperModelSize.BASE
        assert config.ai_backend == AIBackend.LANGCHAIN_OLLAMA
        assert config.listen_timeout == 5.0
        assert config.ai_temperature == 0.7
        assert "exit" in config.exit_commands
    
    def test_invalid_listen_timeout_raises(self):
        """Negative listen_timeout should raise ValueError."""
        with pytest.raises(ValueError, match="listen_timeout must be positive"):
            AssistantConfig(listen_timeout=-1)
    
    def test_invalid_phrase_timeout_raises(self):
        """Negative phrase_timeout should raise ValueError."""
        with pytest.raises(ValueError, match="phrase_timeout must be positive"):
            AssistantConfig(phrase_timeout=0)
    
    def test_invalid_temperature_raises(self):
        """Temperature outside 0-1 should raise ValueError."""
        with pytest.raises(ValueError, match="ai_temperature must be between"):
            AssistantConfig(ai_temperature=1.5)
    
    def test_invalid_volume_raises(self):
        """Volume outside 0-1 should raise ValueError."""
        with pytest.raises(ValueError, match="speech_volume must be between"):
            AssistantConfig(speech_volume=-0.1)
    
    def test_invalid_speech_rate_raises(self):
        """Non-positive speech_rate should raise ValueError."""
        with pytest.raises(ValueError, match="speech_rate must be positive"):
            AssistantConfig(speech_rate=0)


class TestAIProcessorInterface:
    """Test the AIProcessor abstract base class."""
    
    def test_ai_processor_is_abstract(self):
        """AIProcessor should not be instantiable directly."""
        with pytest.raises(TypeError):
            AIProcessor()
    
    def test_langchain_ollama_processor_instantiates(self):
        """LangChainOllamaProcessor should instantiate without error."""
        processor = LangChainOllamaProcessor(model="test-model")
        assert processor is not None
    
    def test_processor_with_system_prompt(self):
        """Processor should initialize with system prompt in messages."""
        processor = LangChainOllamaProcessor(
            model="test-model",
            system_prompt="You are helpful"
        )
        assert len(processor.messages) == 1
        assert isinstance(processor.messages[0], SystemMessage)
        assert processor.messages[0].content == "You are helpful"
    
    def test_processor_without_system_prompt(self):
        """Processor without system prompt should have empty messages."""
        processor = LangChainOllamaProcessor(model="test-model")
        assert len(processor.messages) == 0
    
    def test_reset_context_clears_messages(self):
        """reset_context should clear messages but keep system prompt."""
        processor = LangChainOllamaProcessor(
            model="test-model",
            system_prompt="Be helpful"
        )
        # Manually add a message to simulate conversation
        processor.messages.append(HumanMessage(content="Hello"))
        processor.messages.append(AIMessage(content="Hi"))
        
        processor.reset_context()
        
        # Should only have system prompt
        assert len(processor.messages) == 1
        assert isinstance(processor.messages[0], SystemMessage)
    
    def test_reset_context_without_system_prompt(self):
        """reset_context without system prompt should result in empty messages."""
        processor = LangChainOllamaProcessor(model="test-model")
        processor.messages.append(HumanMessage(content="Hello"))
        
        processor.reset_context()
        
        assert len(processor.messages) == 0
    
    def test_process_rejects_empty_input(self):
        """process should raise AIProcessingError for empty input."""
        processor = LangChainOllamaProcessor(model="test-model")
        
        with pytest.raises(AIProcessingError, match="cannot be empty"):
            processor.process("")
    
    def test_process_rejects_whitespace_input(self):
        """process should raise AIProcessingError for whitespace-only input."""
        processor = LangChainOllamaProcessor(model="test-model")
        
        with pytest.raises(AIProcessingError, match="cannot be empty"):
            processor.process("   ")
