import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt  # Add this missing import

# Import these functions - they should be in the same file or imported properly
def cross_entropy_loss(logits, labels, label_smoothing=0.0):
    """Cross-entropy loss with optional label smoothing"""
    return F.cross_entropy(logits, labels, label_smoothing=label_smoothing)

def l2_regularization(params):
    """L2 regularization"""
    return sum((p ** 2).sum() for p in params if p.requires_grad)

def plot_attention(attn_weights, modality_name="image"):
    """Plot attention weights"""
    attn = attn_weights.mean(dim=0).mean(dim=0).detach().cpu().numpy()
    
    plt.figure(figsize=(10, 5))
    plt.plot(attn)
    plt.title(f"Attention Weights for {modality_name}")
    plt.xlabel("Token Position")
    plt.ylabel("Attention Score")
    plt.grid(True)
    plt.show()

def train_bottlenecks_mbt_style(
    epoch, modality_inputs, labels, model, optimizer,
    l2_decay=1e-5, label_smoothing=0.1
):
    """Training function for one epoch"""
    model.train()
    optimizer.zero_grad()

    # Move inputs to the same device as model
    device = next(model.parameters()).device
    modality_inputs = {modality: tokens.to(device) for modality, tokens in modality_inputs.items()}
    
    if not isinstance(labels, torch.Tensor):
        labels = torch.tensor(labels, dtype=torch.long)
    labels = labels.to(device)

    # Normalize embeddings
    modality_inputs_norm = {
        modality: F.normalize(tokens, dim=-1) for modality, tokens in modality_inputs.items()
    }

    # Validate input shapes
    for modality, tokens in modality_inputs_norm.items():
        if tokens.dim() != 3:
            raise ValueError(f"Expected input shape [B, T, D] for modality {modality}, got {tokens.shape}")

    # Forward pass
    b_tokens, attn_all, logits = model(modality_inputs_norm)

    # Cross-entropy loss
    loss_ce = cross_entropy_loss(logits, labels, label_smoothing=label_smoothing)

    # Regularization loss
    loss_reg = l2_regularization(model.parameters()) * l2_decay

    # Total loss
    total_loss = loss_ce + loss_reg
    total_loss.backward()
    optimizer.step()
    
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).sum().item()
    accuracy = correct / labels.size(0)
    
    # Plot attention weights for the last layer (all modalities)
    if epoch % 50 == 0:
        for i, modality in enumerate(modality_inputs.keys()):
            last_attn = attn_all[-1][i].mean(dim=1)
            print(f"Plotting attention for {modality}")
            plot_attention(last_attn, modality_name=modality)

    print(f"Epoch {epoch} | Loss: {total_loss.item():.4f} | CE: {loss_ce.item():.4f} | "
          f"L2: {loss_reg.item():.4f} | Acc: {accuracy * 100:.2f}%")
    
    return {
        "total_loss": total_loss.item(),
        "ce_loss": loss_ce.item(),
        "reg_loss": loss_reg.item(),
        "accuracy": accuracy
    }

def train_mbt(
    train_image_embeddings,
    train_text_embeddings,
    train_labels,
    val_image_embeddings=None,
    val_text_embeddings=None,
    val_labels=None,
    hidden_size=512,
    num_fusion_layers=6,
    num_heads=8,
    mlp_dim=2048,
    n_bottlenecks=16,
    learning_rate=1e-4,
    num_layers=2,
    dropout=0.1,
    num_epochs=200,
    batch_size=100,
    l2_decay=0,
    label_smoothing=0.1,
    num_classes=1000,
):
    """Main training function"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from models.mbt import MBT

    # Validate embedding shape
    input_dim = train_image_embeddings.shape[-1]
    assert hidden_size == input_dim, f"hidden_size ({hidden_size}) must match embedding dim ({input_dim})"

    # Modality config
    modalities = {
        "text": {"num_layers": num_layers, "dropout": dropout},
        "image": {"num_layers": num_layers, "dropout": dropout}
    }

    # Initialize model
    model = MBT(
        modalities=modalities,
        hidden_size=hidden_size,
        num_fusion_layers=num_fusion_layers,
        num_heads=num_heads,
        mlp_dim=mlp_dim,
        num_classes=num_classes,
        n_bottlenecks=n_bottlenecks
    ).to(device)

    image_embeddings_local = train_image_embeddings.clone().detach().to(device)
    text_embeddings_local = train_text_embeddings.clone().detach().to(device)
    labels_local = train_labels.clone().detach().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    num_samples = image_embeddings_local.shape[0]

    for epoch in range(num_epochs):
        for start in range(0, num_samples, batch_size):
            end = start + batch_size
            batch_images = image_embeddings_local[start:end]
            batch_texts = text_embeddings_local[start:end]
            batch_labels = labels_local[start:end]

            modality_inputs = {
                "image": batch_images,
                "text": batch_texts
            }

            train_bottlenecks_mbt_style(
                epoch=epoch,
                modality_inputs=modality_inputs,
                labels=batch_labels,
                model=model,
                optimizer=optimizer,
                l2_decay=l2_decay,
                label_smoothing=label_smoothing
            )

        # Validation at the end of each epoch
        if val_image_embeddings is not None and val_text_embeddings is not None and val_labels is not None:
            model.eval()
            with torch.no_grad():
                val_modality_inputs = {
                    "image": val_image_embeddings.to(device),
                    "text": val_text_embeddings.to(device)
                }
                val_labels_tensor = val_labels.to(device)
                _, _, val_logits = model(val_modality_inputs)
                val_preds = torch.argmax(val_logits, dim=1)
                val_acc = (val_preds == val_labels_tensor).float().mean().item()
                print(f"Validation Accuracy after epoch {epoch}: {val_acc * 100:.2f}%")

    return model, image_embeddings_local, text_embeddings_local, labels_local