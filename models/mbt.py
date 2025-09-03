import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

class SelfAttentionBlock(nn.Module):
    """Self-attention block for modality-specific encoding"""
    def __init__(self, hidden_size, num_heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_size),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        attn_output, _ = self.attn(x, x, x, need_weights=False)
        x = x + attn_output
        x = self.norm1(x)
        x = x + self.mlp(x)
        x = self.norm2(x)
        return x

class MBTEncoderBlock(nn.Module):
    """MBT Encoder Block with cross-attention for fusion"""
    def __init__(self, hidden_size, num_heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_size),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, bottlenecks, modality_inputs):
        all_attn_weights = []
        x = bottlenecks

        # Cross-attention for each modality
        for modality, tokens in modality_inputs.items():
            attn_output, attn_weights = self.attn(
                query=x,
                key=tokens,
                value=tokens,
                need_weights=True,
                average_attn_weights=False
            )
            x = x + attn_output
            all_attn_weights.append(attn_weights)

        x = self.norm1(x)
        x = x + self.mlp(x)
        x = self.norm2(x)
        return x, all_attn_weights

class MBT(nn.Module):
    """Multi-modal Bottleneck Transformer"""
    def __init__(
        self,
        modalities,  # Dict of modality names to config
        hidden_size=512,
        num_fusion_layers=6,
        num_heads=8,
        mlp_dim=2048,
        num_classes=10,
        n_bottlenecks=16,
        max_seq_len=512
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_bottlenecks = n_bottlenecks

        # Modality-specific encoders
        self.modality_encoders = nn.ModuleDict({
            modality: nn.ModuleList([
                SelfAttentionBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    dropout=config.get("dropout", 0.1)
                ) for _ in range(config.get("num_layers", 2))
            ]) for modality, config in modalities.items()
        })

        # Positional embeddings for each modality
        self.positional_embeddings = nn.ParameterDict({
            modality: nn.Parameter(torch.randn(1, max_seq_len, hidden_size))
            for modality in modalities.keys()
        })

        # Bottleneck Tokens
        self.bottlenecks = nn.Parameter(torch.randn(1, n_bottlenecks, hidden_size))

        # Fusion transformer
        self.encoder_blocks = nn.ModuleList([
            MBTEncoderBlock(hidden_size, num_heads, mlp_dim) for _ in range(num_fusion_layers)
        ])

        # Classification head
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, modality_inputs):
        batch_size = next(iter(modality_inputs.values())).size(0)

        # Modality-specific encoding with positional embeddings
        modality_tokens = {}
        for modality, tokens in modality_inputs.items():
            seq_len = tokens.size(1)
            pos_emb = self.positional_embeddings[modality][:, :seq_len, :]
            x = tokens + pos_emb.expand(batch_size, -1, -1)
            for block in self.modality_encoders[modality]:
                x = block(x)
            modality_tokens[modality] = x

        # Fusion with bottlenecks
        x = self.bottlenecks.expand(batch_size, -1, -1)
        all_attn_weights = []
        for block in self.encoder_blocks:
            x, attn_weights = block(x, modality_tokens)
            all_attn_weights.append(attn_weights)

        # Classifier
        pooled = x.mean(dim=1)
        logits = self.head(pooled)

        return x, all_attn_weights, logits

    def predict(self, modality_inputs):
        self.eval()
        with torch.no_grad():
            _, _, logits = self(modality_inputs)
            probs = torch.softmax(logits, dim=-1)
        return logits, probs