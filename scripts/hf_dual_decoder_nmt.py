"""
HuggingFace Transformers NMT Model with Shared Encoder and Dual Decoders
for Hindi ↔ Kinnauri Translation

This implementation uses a shared encoder with separate decoders for each language direction,
allowing more efficient training and better language-specific modeling.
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
    EncoderDecoderConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
    PreTrainedConfig,
    BertModel,
    BertConfig,
    BertPreTrainedModel
)
from transformers.modeling_outputs import Seq2SeqLMOutput


class SharedEncoderDualDecoderConfig(PretrainedConfig):
    """
    Configuration class for shared encoder with dual decoder NMT model.
    
    This model uses one shared encoder and two separate decoders:
    - One decoder for Hindi output
    - One decoder for Kinnauri output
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
        share_cross_attention: bool = False,
        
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
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            unk_token_id=unk_token_id,
            **kwargs
        )
        
        # Vocabulary settings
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
        self.share_cross_attention = share_cross_attention
        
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


class SharedEncoderBert(BertPreTrainedModel):
    """
    Shared BERT encoder for both translation directions.
    """
    
    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.bert = BertModel(config)
        
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        # Return last hidden state and attention weights
        return {
            "last_hidden_state": outputs.last_hidden_state,
            "hidden_states": outputs.hidden_states if output_hidden_states else None,
            "attentions": outputs.attentions if output_attentions else None,
        }


class LanguageSpecificDecoder(BertPreTrainedModel):
    """
    Language-specific decoder based on BERT architecture.
    """
    
    def __init__(self, config: BertConfig, is_decoder: bool = True):
        super().__init__(config)
        self.bert = BertModel(config, add_cross_attention=is_decoder)
        
        # Output projection layer
        self.output_projection = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Initialize weights
        self.post_init()
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        # Project to vocabulary
        logits = self.output_projection(outputs.last_hidden_state)
        
        return {
            "logits": logits,
            "last_hidden_state": outputs.last_hidden_state,
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions,
            "past_key_values": outputs.past_key_values,
        }


class SharedEncoderDualDecoderModel(PreTrainedModel):
    """
    Shared Encoder with Dual Decoders model for Hindi ↔ Kinnauri NMT.
    
    Architecture:
    - Shared encoder: processes input language (Hindi or Kinnauri)
    - Decoder 1: Generates Hindi output
    - Decoder 2: Generates Kinnauri output
    
    This allows:
    1. Shared representation learning for both languages
    2. Language-specific generation
    3. Efficient training on parallel data
    4. Easy switching between translation directions
    """
    
    config_class = SharedEncoderDualDecoderConfig
    
    def __init__(self, config: SharedEncoderDualDecoderConfig):
        super().__init__(config)
        self.config = config
        
        # Create shared encoder configuration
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
            is_encoder_decoder=False,  # Pure encoder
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
        self.hindi_decoder = LanguageSpecificDecoder(decoder_hi_config, is_decoder=True)
        self.kinnauri_decoder = LanguageSpecificDecoder(decoder_kp_config, is_decoder=True)
        
        # Tie embeddings if specified
        if config.share_encoder_embeddings:
            self._tie_encoder_decoder_embeddings()
        
        # Initialize weights
        self.post_init()
    
    def _tie_encoder_decoder_embeddings(self):
        """Tie encoder and decoder embeddings."""
        if (
            hasattr(self.shared_encoder, "bert")
            and hasattr(self.hindi_decoder, "bert") 
            and hasattr(self.kinnauri_decoder, "bert")
        ):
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
        encoder_outputs: Optional[Dict[str, torch.Tensor]] = None,
        past_key_values_hi: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
        past_key_values_kp: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        decoder_inputs_embeds_hi: Optional[torch.FloatTensor] = None,
        decoder_inputs_embeds_kp: Optional[torch.FloatTensor] = None,
        labels_hi: Optional[torch.LongTensor] = None,
        labels_kp: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        target_language: str = "hi",  # "hi" for Hindi, "kp" for Kinnauri
        **kwargs
    ) -> Seq2SeqLMOutput:
        """
        Forward pass for the dual decoder model.
        
        Args:
            input_ids: Indices of input sequence tokens
            attention_mask: Mask to avoid performing attention on padding tokens
            decoder_input_ids_hi/decoder_input_ids_kp: Decoder input tokens for each language
            decoder_attention_mask_hi/decoder_attention_mask_kp: Decoder attention masks
            encoder_outputs: Precomputed encoder outputs
            past_key_values_hi/past_key_values_kp: Precomputed key-value pairs
            inputs_embeds: Embedded representation of input tokens
            decoder_inputs_embeds_hi/decoder_inputs_embeds_kp: Embedded decoder inputs
            labels_hi/labels_kp: Labels for computing loss
            use_cache: Whether to use cache for faster decoding
            output_attentions: Whether to return attention weights
            output_hidden_states: Whether to return hidden states
            return_dict: Whether to return a dictionary
            target_language: Which decoder to use ("hi" or "kp")
            
        Returns:
            Seq2SeqLMOutput containing loss, logits, etc.
        """
        
        # Get encoder outputs
        if encoder_outputs is None:
            encoder_outputs = self.shared_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=True,
            )
        
        # Select appropriate decoder
        if target_language == "hi":
            decoder = self.hindi_decoder
            decoder_input_ids = decoder_input_ids_hi
            decoder_attention_mask = decoder_attention_mask_hi
            decoder_inputs_embeds = decoder_inputs_embeds_hi
            past_key_values = past_key_values_hi
            labels = labels_hi
        elif target_language == "kp":
            decoder = self.kinnauri_decoder
            decoder_input_ids = decoder_input_ids_kp
            decoder_attention_mask = decoder_attention_mask_kp
            decoder_inputs_embeds = decoder_inputs_embeds_kp
            past_key_values = past_key_values_kp
            labels = labels_kp
        else:
            raise ValueError(f"Invalid target_language: {target_language}. Must be 'hi' or 'kp'")
        
        # Decode with selected decoder
        decoder_outputs = decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_outputs["last_hidden_state"],
            encoder_attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=decoder_inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        
        # Calculate loss if labels are provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=self.config.pad_token_id)
            loss = loss_fct(decoder_outputs["logits"].view(-1, decoder_outputs["logits"].size(-1)), labels.view(-1))
        
        return Seq2SeqLMOutput(
            loss=loss,
            logits=decoder_outputs["logits"],
            past_key_values=decoder_outputs["past_key_values"],
            decoder_hidden_states=decoder_outputs["hidden_states"],
            decoder_attentions=decoder_outputs["attentions"],
            encoder_last_hidden_state=encoder_outputs["last_hidden_state"],
            encoder_hidden_states=encoder_outputs["hidden_states"],
            encoder_attentions=encoder_outputs["attentions"],
        )
    
    def generate_hi(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        **generation_kwargs
    ) -> torch.LongTensor:
        """Generate Hindi translation."""
        return self.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_language="hi",
            **generation_kwargs
        )
    
    def generate_kp(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        **generation_kwargs
    ) -> torch.LongTensor:
        """Generate Kinnauri translation."""
        return self.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_language="kp",
            **generation_kwargs
        )
    
    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        target_language: str = "hi",
        max_length: Optional[int] = None,
        num_beams: Optional[int] = None,
        **kwargs
    ) -> torch.LongTensor:
        """
        Generate translation for the given input.
        
        Args:
            input_ids: Tokenized input sequence
            attention_mask: Attention mask for the input
            target_language: Target language ("hi" or "kp")
            max_length: Maximum generation length
            num_beams: Number of beams for beam search
            **kwargs: Additional generation parameters
            
        Returns:
            Generated token sequence
        """
        # Use config defaults if not provided
        max_length = max_length or self.config.max_length
        num_beams = num_beams or self.config.num_beams
        
        # Select appropriate decoder
        if target_language == "hi":
            decoder = self.hindi_decoder
        elif target_language == "kp":
            decoder = self.kinnauri_decoder
        else:
            raise ValueError(f"Invalid target_language: {target_language}. Must be 'hi' or 'kp'")
        
        # Get encoder outputs
        encoder_outputs = self.shared_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        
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
            encoder_attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=self.config.early_stopping,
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
    """
    Create a new SharedEncoderDualDecoderModel with specified parameters.
    
    Args:
        vocab_size: Size of the vocabulary (default: 36277 from current data)
        encoder_layers: Number of encoder transformer layers
        decoder_layers: Number of decoder transformer layers
        d_model: Hidden dimension of the model
        encoder_ffn_dim: Feed-forward network dimension for encoder
        decoder_ffn_dim: Feed-forward network dimension for decoder
        encoder_attention_heads: Number of attention heads in encoder
        decoder_attention_heads: Number of attention heads in decoder
        dropout: Dropout probability
        attention_dropout: Attention dropout probability
        activation_dropout: Activation dropout probability
        share_encoder_embeddings: Whether to share encoder and decoder embeddings
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured SharedEncoderDualDecoderModel instance
    """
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


def load_vocabulary_from_fairseq(dict_path: str) -> Tuple[List[str], Dict[str, int]]:
    """
    Load vocabulary from Fairseq dictionary file.
    
    Args:
        dict_path: Path to Fairseq dictionary file
        
    Returns:
        Tuple of (vocabulary list, token-to-index mapping)
    """
    vocab = []
    token_to_idx = {}
    
    with open(dict_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if line:
                token = line.split()[0]  # Get token, ignore frequency
                vocab.append(token)
                token_to_idx[token] = idx
    
    return vocab, token_to_idx


def create_tokenizer_from_vocab(vocab: List[str]) -> PreTrainedTokenizer:
    """
    Create a simple tokenizer from vocabulary list.
    
    Args:
        vocab: List of vocabulary tokens
        
    Returns:
        Configured PreTrainedTokenizer instance
    """
    # Create a simple tokenizer using the vocabulary
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    # Update tokenizer vocabulary
    vocab_tokens = vocab
    tokenizer.vocab = {token: idx for idx, token in enumerate(vocab_tokens)}
    tokenizer.ids_to_tokens = {idx: token for idx, token in enumerate(vocab_tokens)}
    tokenizer.vocab_size = len(vocab_tokens)
    
    # Set special tokens
    tokenizer.bos_token = "<s>"
    tokenizer.eos_token = "</s>"
    tokenizer.pad_token = "<pad>"
    tokenizer.unk_token = "<unk>"
    
    return tokenizer


# Utility function for easy model creation from existing data
def create_dual_decoder_model_from_fairseq_data(
    dict_path_hi: str = "data/bin/final_hikp/dict.hi.txt",
    dict_path_kp: str = "data/bin/final_hikp/dict.kp.txt",
    **model_kwargs
) -> Tuple[SharedEncoderDualDecoderModel, PreTrainedTokenizer]:
    """
    Create a SharedEncoderDualDecoderModel from existing Fairseq data.
    
    Args:
        dict_path_hi: Path to Hindi Fairseq dictionary file
        dict_path_kp: Path to Kinnauri Fairseq dictionary file
        **model_kwargs: Additional model configuration parameters
        
    Returns:
        Tuple of (model, tokenizer)
    """
    # Load vocabularies
    vocab_hi, token_to_idx_hi = load_vocabulary_from_fairseq(dict_path_hi)
    vocab_kp, token_to_idx_kp = load_vocabulary_from_fairseq(dict_path_kp)
    
    # Use shared vocabulary (assume they're the same for now)
    shared_vocab = vocab_hi  # or merge both vocabularies if needed
    tokenizer = create_tokenizer_from_vocab(shared_vocab)
    
    # Create model with vocabulary sizes
    model = create_shared_dual_decoder_model(
        vocab_size=len(shared_vocab),
        tgt_vocab_size_hi=len(vocab_hi),
        tgt_vocab_size_kp=len(vocab_kp),
        **model_kwargs
    )
    
    return model, tokenizer


# Example usage and training setup
if __name__ == "__main__":
    # Example of creating and using the model
    print("Creating Shared Encoder Dual Decoder Model for Hindi-Kinnauri NMT...")
    
    # Create model
    model, tokenizer = create_dual_decoder_model_from_fairseq_data()
    
    print(f"Model created with {model.config.vocab_size} vocabulary size")
    print(f"Encoder layers: {model.config.encoder_layers}")
    print(f"Decoder layers: {model.config.decoder_layers}")
    print(f"Hidden dimension: {model.config.d_model}")
    
    # Example forward pass
    sample_input = "नमस्ते दुनिया में आपका स्वागत है"
    encoded_input = tokenizer.encode(sample_input, return_tensors="pt")
    
    with torch.no_grad():
        # Test Hindi generation
        print("\nTesting Hindi generation...")
        hi_output = model.generate_hi(
            input_ids=encoded_input["input_ids"],
            attention_mask=encoded_input["attention_mask"],
            max_length=50,
            num_beams=3
        )
        hi_translation = tokenizer.decode(hi_output[0], skip_special_tokens=True)
        print(f"Input: {sample_input}")
        print(f"Generated Hindi: {hi_translation}")
        
        # Test Kinnauri generation
        print("\nTesting Kinnauri generation...")
        kp_output = model.generate_kp(
            input_ids=encoded_input["input_ids"],
            attention_mask=encoded_input["attention_mask"],
            max_length=50,
            num_beams=3
        )
        kp_translation = tokenizer.decode(kp_output[0], skip_special_tokens=True)
        print(f"Generated Kinnauri: {kp_translation}")
    
    print("\nModel successfully created and tested!")