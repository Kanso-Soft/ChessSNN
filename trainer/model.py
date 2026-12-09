import torch
import torch.nn as nn
import torch.nn.functional as F

class FastSigmoidSurrogate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_val, threshold=1.0):
        ctx.save_for_backward(input_val)
        ctx.threshold = threshold
        return (input_val >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        input_val, = ctx.saved_tensors
        # Derivative of FastSigmoid: 1 / (1 + |x|)^2
        alpha = 2.0
        grad = 1.0 / (1.0 + alpha * (input_val - ctx.threshold).abs()).pow(2)
        return grad_output * grad, None

def surrogate_spike(v, threshold=1.0):
    return FastSigmoidSurrogate.apply(v, threshold)

class FlyBrainSNN(nn.Module):
    """
    Spiking Neural Network mirroring the 4096 Kenyon Cell Drosophila Mushroom Body.
    - Input: 768 sparse binary features (64 squares x 12 piece types).
    - Hidden: 4096 Kenyon Cells (2048 White hemisphere + 2048 Black hemisphere).
    - Connectivity: 8 sparse claw synapses per KC.
    - Lateral Inhibition: APL GABA Winner-Take-All Top-K (128 active spikes = 3.125%).
    - Output: 1 Value MBON (Position evaluation) + 64 Policy MBONs.
    """
    def __init__(self, num_kc=4096, claws_per_kc=8, top_k=128):
        super().__init__()
        self.num_kc = num_kc
        self.claws_per_kc = claws_per_kc
        self.top_k = top_k

        # Fixed random claw indices [4096, 8]
        self.register_buffer(
            'claw_indices',
            torch.randint(0, 768, (num_kc, claws_per_kc), dtype=torch.long)
        )

        # Synaptic claw weights [4096, 8]
        self.claw_weights = nn.Parameter(torch.randn(num_kc, claws_per_kc) * 0.1)
        self.thresholds = nn.Parameter(torch.ones(num_kc) * 0.5)

        # Output MBON layer
        self.mbon_eval = nn.Linear(num_kc, 1)
        self.mbon_policy = nn.Linear(num_kc, 64)

    def forward(self, x):
        # x: [Batch, 768] (binary features)
        batch_size = x.size(0)

        # Gather inputs through claw synapses: [Batch, 4096, 8]
        claw_inputs = x[:, self.claw_indices] # [B, 4096, 8]
        membrane = (claw_inputs * self.claw_weights).sum(dim=-1) # [B, 4096]

        # APL GABA Lateral Inhibition: Keep only Top-K potentials per hemisphere
        v_diff = membrane - self.thresholds

        # White hemisphere [0..2048] Top-K
        w_diff = v_diff[:, :2048]
        topk_w_vals, _ = torch.topk(w_diff, self.top_k, dim=-1)
        kth_w = topk_w_vals[:, -1].unsqueeze(-1)
        w_spikes = surrogate_spike(w_diff, kth_w)

        # Black hemisphere [2048..4096] Top-K
        b_diff = v_diff[:, 2048:]
        topk_b_vals, _ = torch.topk(b_diff, self.top_k, dim=-1)
        kth_b = topk_b_vals[:, -1].unsqueeze(-1)
        b_spikes = surrogate_spike(b_diff, kth_b)

        spikes = torch.cat([w_spikes, b_spikes], dim=-1) # [B, 4096]

        # MBON Outputs
        eval_score = self.mbon_eval(spikes) # [B, 1]
        policy_logits = self.mbon_policy(spikes) # [B, 64]

        return eval_score, policy_logits, spikes
