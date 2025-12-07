"""
Simplified HuggingFace Transformers NMT Model with Shared Encoder and Dual Decoders
for Hindi ↔ Kinnauri Translation

This is a simplified version that works with standard HuggingFace components.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple, Union
from pathlib import Path
import os

from transformers import (
    AutoConfig, 
    AutoTokenizer,
    EncoderDecoderModel,
    PreTrainedModel,
    PreTrainedTokenizer,
    BertModel,
    BertConfig,
    BertPreTrainedModel
)
from transformers.modeling_outputs import Seq2SeqLMOutput


class SharedEncoderDualDecoderConfig:
    """
    Configuration class for shared encoder with dual decoder NMT model.
    """
    
    def __init__(
        self,
        vocab_size: int = 36277,
        src_vocab_size: Optional[int] = None,
        tgt_vocab_size_hi: Optional[int] = None,
        tgt_vocab_size_kp: Optional[int] = None,
        
        # Architecture (matching current Fairseq setup)
        encoder_layers: int = 4,
        decoder_layers: int = 4,
        encoder_ffn_dim: int = 1200,
        decoder_ffn_dim: int = 1200,
        encoder_attention_heads: int = 4,
        decoder_attention_heads: int = 4,
        d_model: int = 600,
        
        # Embedding
        embed_dim: int = 600,
        share_encoder_embeddings: bool = True,
        
        # Regularization
        dropout: float = 0.3,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        
        # Model specifics
        encoder_layerdrop: float = 0.0,
        decoder_layerdrop: float = 0.0,
        use_cache: bool = True,
        
        # Generation
        max_length: int = 512,
        num_beams: int = 5,
        early_stopping: bool = True,
        
        # Special tokens
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        unk_token_id: int = 3,
        
        **kwargs
    ):
        # Store configuration
        self.vocab_size = vocab_size
        self.src_vocab_size = src_vocab_size or vocab_size
        self.tgt_vocab_size_hi = tgt_vocab_size_hi or vocab_size
        self.tgt_vocab_size_kp = tgt_vocab_size_kp or vocab_size
        
        # Architecture
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers
        self.encoder_ffn_dim = encoder_ffn_dim
        self.decoder_ffn_dim = decoder_ffn_dim
        self.encoder_attention_heads = encoder_attention_heads
        self.decoder_attention_heads = decoder_attention_heads
        self.d_model = d_model
        
        # Embedding
        self.embed_dim = embed_dim
        self.share_encoder_embeddings = share_encoder_embeddings
        
        # Regularization
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        
        # Model specifics
        self.encoder_layerdrop = encoder_layerdrop
        self.decoder_layerdrop = decoder_layerdrop
        self.use_cache = use_cache
        
        # Generation
        self.max_length = max_length
        self.num_beams = num_beams
        self.early_stopping = early_stopping
        
        # Special tokens
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.unk_token_id = unk_token_id
        
        # Store additional kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)


class SharedEncoderBert(BertPreTrainedModel):
    """Shared BERT encoder for both translation directions."""
    
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config)
        
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
        
        return {
            "last_hidden_state": outputs.last_hidden_state,
            "hidden_states": outputs.hidden_states if hasattr(outputs, 'hidden_states') else None,
            "attentions": outputs.attentions if hasattr(outputs, 'attentions') else None,
        }


class LanguageSpecificDecoder(BertPreTrainedModel):
    """Language-specific decoder based on BERT architecture."""
    
    def __init__(self, config, vocab_size):
        super().__init__(config)
        self.bert = BertModel(config, add_cross_attention=True)
        self.vocab_size = vocab_size
        
        # Output projection layer
        self.output_projection = nn.Linear(config.hidden_size, vocab_size, bias=False)
        
        # Initialize weights
        self.post_init()
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            **kwargs
        )
        
        # Project to vocabulary
        logits = self.output_projection(outputs.last_hidden_state)
        
        return {
            "logits": logits,
            "last_hidden_state": outputs.last_hidden_state,
            "hidden_states": outputs.hidden_states if hasattr(outputs, 'hidden_states') else None,
            "attentions": outputs.attentions if hasattr(outputs, 'attentions') else None,
            "past_key_values": outputs.past_key_values if hasattr(outputs, 'past_key_values') else None,
        }


class SharedEncoderDualDecoderModel(PreTrainedModel):
    """
    Shared Encoder with Dual Decoders model for Hindi ↔ Kinnauri NMT.
    
    Architecture:
    - Shared encoder: processes input language (Hindi or Kinnauri)
    - Decoder 1: Generates Hindi output
    - Decoder 2: Generates Kinnauri output
    """
    
    config_class = SharedEncoderDualDecoderConfig
    
    def __init__(self, config: SharedEncoderDualDecoderConfig):
        super().__init__(config)
        self.config = config
        
        # Create shared encoder
        encoder_config = BertConfig(
            vocab_size=config.src_vocab_size,
            hidden_size=config.d_model,
            num_hidden_layers=config.encoder_layers,
            num_attention_heads=config.encoder_attention_heads,
            intermediate_size=config.encoder_ffn_dim,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.attention_dropout,
            max_position_embeddings=config.max_length,
            use_cache=config.use_cache,
        )
        
        # Create decoder configurations
        decoder_hi_config = BertConfig(
            vocab_size=config.tgt_vocab_size_hi,
            hidden_size=config.d_model,
            num_hidden_layers=config.decoder_layers,
            num_attention_heads=config.decoder_attention_heads,
            intermediate_size=config.decoder_ffn_dim,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.attention_dropout,
            max_position_embeddings=config.max_length,
            use_cache=config.use_cache,
            is_decoder=True,
            add_cross_attention=True,
        )
        
        decoder_kp_config = BertConfig(
            vocab_size=config.tgt_vocab_size_kp,
            hidden_size=config.d_model,
            num_hidden_layers=config.decoder_layers,
            num_attention_heads=config.decoder_attention_heads,
            intermediate_size=config.decoder_ffn_dim,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.attention_dropout,
            max_position_embeddings=config.max_length,
            use_cache=config.use_cache,
            is_decoder=True,
            add_cross_attention=True,
        )
        
        # Initialize models
        self.shared_encoder = SharedEncoderBert(encoder_config)
        self.hindi_decoder = LanguageSpecificDecoder(decoder_hi_config, config.tgt_vocab_size_hi)
        self.kinnauri_decoder = LanguageSpecificDecoder(decoder_kp_config, config.tgt_vocab_size_kp)
        
        # Tie embeddings if specified
        if config.share_encoder_embeddings:
            self._tie_encoder_decoder_embeddings()
        
        # Initialize weights
        self.post_init()
    
    def _tie_encoder_decoder_embeddings(self):
        """Tie encoder and decoder embeddings."""
        if hasattr(self.shared_encoder, 'bert') and hasattr(self.hindi_decoder, 'bert'):
            self.shared_encoder.bert.embeddings.word_embeddings.weight = (
                self.hindi_decoder.bert.embeddings.word_embeddings.weight
            )
            self.shared_encoder.bert.embeddings.word_embeddings.weight = (
                self.kinnauri_decoder.bert.embeddings.word_embeddings.weight
            )
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        decoder_input_ids_hi: Optional[torch.LongTensor] = None,
        decoder_attention_mask_hi: Optional[torch.BoolTensor] = None,
        decoder_input_ids_kp: Optional[torch.LongTensor] = None,
        decoder_attention_mask_kp: Optional[torch.BoolTensor] = None,
        labels_hi: Optional[torch.LongTensor] = None,
        labels_kp: Optional[torch.LongTensor] = None,
        target_language: str = "hi",  # "hi" for Hindi, "kp" for Kinnauri
        **kwargs
    ) -> Seq2SeqLMOutput:
        """Forward pass for dual decoder model."""
        
        # Get encoder outputs
        encoder_outputs = self.shared_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        # Select appropriate decoder
        if target_language == "hi":
            decoder = self.hindi_decoder
            decoder_input_ids = decoder_input_ids_hi
            decoder_attention_mask = decoder_attention_mask_hi
            labels = labels_hi
        elif target_language == "kp":
            decoder = self.kinnauri_decoder
            decoder_input_ids = decoder_input_ids_kp
            decoder_attention_mask = decoder_attention_mask_kp
            labels = labels_kp
        else:
            raise ValueError(f"Invalid target_language: {target_language}. Must be 'hi' or 'kp'")
        
        # Decode with selected decoder
        decoder_outputs = decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_outputs["last_hidden_state"],
            encoder_attention_mask=attention_mask,
            **kwargs
        )
        
        # Calculate loss if labels are provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=self.config.pad_token_id)
            loss = loss_fct(decoder_outputs["logits"].view(-1, decoder_outputs["logits"].size(-1)), labels.view(-1))
        
        return Seq2SeqLMOutput(
            loss=loss,
            logits=decoder_outputs["logits"],
            past_key_values=decoder_outputs.get("past_key_values"),
            decoder_hidden_states=decoder_outputs.get("hidden_states"),
            decoder_attentions=decoder_outputs.get("attentions"),
            encoder_last_hidden_state=encoder_outputs["last_hidden_state"],
            encoder_hidden_states=encoder_outputs.get("hidden_states"),
            encoder_attentions=encoder_outputs.get("attentions"),
        )
    
    def generate_hi(self, input_ids: torch.LongTensor, **kwargs) -> torch.LongTensor:
        """Generate Hindi translation."""
        return self._generate_with_decoder(input_ids, "hi", **kwargs)
    
    def generate_kp(self, input_ids: torch.LongTensor, **kwargs) -> torch.LongTensor:
        """Generate Kinnauri translation."""
        return self._generate_with_decoder(input_ids, "kp", **kwargs)
    
    def _generate_with_decoder(self, input_ids: torch.LongTensor, target_language: str, **kwargs):
        """Internal generation method."""
        # Get encoder outputs
        encoder_outputs = self.shared_encoder(input_ids=input_ids)
        
        # Select appropriate decoder
        if target_language == "hi":
            decoder = self.hindi_decoder
        elif target_language == "kp":
            decoder = self.kinnauri_decoder
        else:
            raise ValueError(f"Invalid target_language: {target_language}")
        
        # Prepare decoder inputs
        decoder_input_ids = torch.tensor(
            [[self.config.bos_token_id]], 
            dtype=torch.long, 
            device=input_ids.device
        ).expand(input_ids.size(0), -1)
        
        # Generate using selected decoder
        return decoder.generate(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_outputs["last_hidden_state"],
            **kwargs
        )


def create_shared_dual_decoder_model(
    vocab_size: int = 36277,
    encoder_layers: int = 4,
    decoder_layers: int = 4,
    d_model: int = 600,
    encoder_ffn_dim: int = 1200,
    decoder_ffn_dim: int = 1200,
    encoder_attention_heads: int = 4,
    decoder_attention_heads: int = 4,
    dropout: float = 0.3,
    attention_dropout: float = 0.1,
    activation_dropout: float = 0.1,
    share_encoder_embeddings: bool = True,
    **kwargs
) -> SharedEncoderDualDecoderModel:
    """Create a new SharedEncoderDualDecoderModel with specified parameters."""
    config = SharedEncoderDualDecoderConfig(
        vocab_size=vocab_size,
        encoder_layers=encoder_layers,
        decoder_layers=decoder_layers,
        d_model=d_model,
        encoder_ffn_dim=encoder_ffn_dim,
        decoder_ffn_dim=decoder_ffn_dim,
        encoder_attention_heads=encoder_attention_heads,
        decoder_attention_heads=decoder_attention_heads,
        dropout=dropout,
        attention_dropout=attention_dropout,
        activation_dropout=activation_dropout,
        share_encoder_embeddings=share_encoder_embeddings,
        **kwargs
    )
    
    return SharedEncoderDualDecoderModel(config)


def test_model():
    """Test the model implementation."""
    print("Testing Shared Encoder Dual Decoder Model...")
    
    # Create model
    model = create_shared_dual_decoder_model(
        vocab_size=1000,  # Small vocab for testing
        encoder_layers=2,
        decoder_layers=2,
        d_model=256,
        encoder_ffn_dim=512,
        decoder_ffn_dim=512,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        dropout=0.1,
        attention_dropout=0.1,
        activation_dropout=0.1,
        share_encoder_embeddings=True,
    )
    
    print('✓ Model created successfully')
    print(f'✓ Model type: {type(model).__name__}')
    print(f'✓ Encoder layers: {model.config.encoder_layers}')
    print(f'✓ Decoder layers: {model.config.decoder_layers}')
    print(f'✓ Hidden dim: {model.config.d_model}')
    
    # Test forward pass
    batch_size = 2
    seq_length = 10
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    
    print('Testing forward pass...')
    with torch.no_grad():
        # Test Hindi generation
        outputs_hi = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_language='hi'
        )
        print('✓ Hindi decoder forward pass successful')
        
        # Test Kinnauri generation  
        outputs_kp = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_language='kp'
        )
        print('✓ Kinnauri decoder forward pass successful')
        
        # Test generation methods
        hi_generated = model.generate_hi(
            input_ids=input_ids,
            max_length=20,
            num_beams=2
        )
        print('✓ Hindi generation successful')
        print(f'✓ Generated shape: {hi_generated.shape}')
        
        kp_generated = model.generate_kp(
            input_ids=input_ids,
            max_length=20,
            num_beams=2
        )
        print('✓ Kinnauri generation successful')
        print(f'✓ Generated shape: {kp_generated.shape}')
    
    print('\n🎉 ALL TESTS PASSED! Model implementation is working correctly.')
    return model


if __name__ == "__main__":
    test_model()