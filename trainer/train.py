import torch
import torch.nn as nn
import torch.optim as optim
from model import FlyBrainSNN
import os
import struct

def generate_synthetic_chess_batch(batch_size=128):
    """
    Generates synthetic chess feature batches for distillation / pretraining.
    x: [Batch, 768] (binary piece-square features)
    target_eval: [Batch, 1] (centipawn score / 100)
    target_policy: [Batch] (best move target square index 0..63)
    """
    # Random active piece locations (approx 30 pieces on board)
    x = torch.zeros(batch_size, 768)
    for b in range(batch_size):
        active_indices = torch.randperm(768)[:32]
        x[b, active_indices] = 1.0

    target_eval = torch.randn(batch_size, 1) * 1.5
    target_policy = torch.randint(0, 64, (batch_size,))
    return x, target_eval, target_policy

def train_fly_brain(epochs=10, batch_size=128):
    print("🚀 Starting FlyBrain SNN Pretraining (Stage 1: Surrogate Gradient Distillation)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = FlyBrainSNN().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    eval_criterion = nn.MSELoss()
    policy_criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 100

        for _ in range(batches):
            x, target_eval, target_policy = generate_synthetic_chess_batch(batch_size)
            x, target_eval, target_policy = x.to(device), target_eval.to(device), target_policy.to(device)

            optimizer.zero_grad()
            eval_score, policy_logits, spikes = model(x)

            loss_eval = eval_criterion(eval_score, target_eval)
            loss_pol = policy_criterion(policy_logits, target_policy)
            loss = loss_eval + 0.5 * loss_pol

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / batches
        print(f"Epoch [{epoch}/{epochs}] - Loss: {avg_loss:.4f} | Avg Active Spikes: {spikes.sum(dim=-1).mean().item():.1f}")

    print("✅ Pretraining complete! Exporting to binary .snn...")
    export_to_snn(model, "pretrained_fly_brain.snn")

def export_to_snn(model, output_path):
    model.eval().cpu()
    with open(output_path, "wb") as f:
        # Magic header + version (CHSSNN01, version 1, 4096 cells, gen 1, games 0)
        f.write(b"CHSSNN01")
        f.write(struct.pack("<I", 1)) # Version
        f.write(struct.pack("<I", 4096)) # Cell count
        f.write(struct.pack("<Q", 1)) # Generation
        f.write(struct.pack("<Q", 0)) # Games played

        # Kenyon Cells
        claw_indices = model.claw_indices.numpy()
        claw_weights = model.claw_weights.detach().numpy()
        thresholds = model.thresholds.detach().numpy()

        for i in range(4096):
            f.write(struct.pack("<f", float(thresholds[i])))
            for c in range(8):
                feat_idx = int(claw_indices[i, c])
                weight = float(claw_weights[i, c])
                f.write(struct.pack("<H", feat_idx))
                f.write(struct.pack("<f", weight))

        # MBON
        bias = float(model.mbon_eval.bias.item())
        weights = model.mbon_eval.weight.squeeze(0).detach().numpy()

        f.write(struct.pack("<f", bias))
        for w in weights:
            f.write(struct.pack("<f", float(w)))

    print(f"🎉 Saved binary SNN brain: {output_path} ({os.path.getsize(output_path)} bytes)")

if __name__ == "__main__":
    train_fly_brain(epochs=5, batch_size=64)
