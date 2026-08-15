import torch
import torch.nn.functional as F
from torch import nn


class PlainDeepONet(nn.Module):
    """
    Standard DeepONet baseline without FAST preprocessing.
    """

    def __init__(
        self,
        p,
        depth,
        branch_width,
        trunk_width,
        latent_dim,
        trunk_input_dim=1,
        dropout_rate=0.0,
    ):
        super(PlainDeepONet, self).__init__()
        self.dropout_rate = dropout_rate
        self.latent_dim = latent_dim
        self.trunk_input_dim = trunk_input_dim

        self.branch_hidden_layers = self._build_hidden_layers(p, branch_width, depth)
        branch_out_dim = branch_width if depth > 0 else p
        self.branch_output = nn.Linear(branch_out_dim, latent_dim)

        self.trunk_hidden_layers = self._build_hidden_layers(trunk_input_dim, trunk_width, depth)
        trunk_out_dim = trunk_width if depth > 0 else trunk_input_dim
        self.trunk_output = nn.Linear(trunk_out_dim, latent_dim)

        self.output_bias = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _build_hidden_layers(input_dim, hidden_width, depth):
        layers = nn.ModuleList()
        prev_dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(prev_dim, hidden_width))
            prev_dim = hidden_width
        return layers

    def _encode(self, inputs, hidden_layers, output_layer, is_training=False):
        hidden = inputs
        for layer in hidden_layers:
            hidden = F.relu(layer(hidden))
            if self.dropout_rate > 0:
                hidden = F.dropout(hidden, p=self.dropout_rate, training=is_training)
        return output_layer(hidden)

    def _prepare_trunk_input(self, x, trunk_input=None):
        if trunk_input is None:
            return torch.ones((x.shape[0], self.trunk_input_dim), dtype=x.dtype, device=x.device)

        if trunk_input.dim() == 0:
            trunk_input = trunk_input.view(1, 1)
        elif trunk_input.dim() == 1:
            trunk_input = trunk_input.view(1, -1)

        if trunk_input.shape[0] == 1 and x.shape[0] != 1:
            trunk_input = trunk_input.expand(x.shape[0], -1)
        if trunk_input.shape[0] != x.shape[0]:
            raise ValueError("trunk_input batch size does not match x batch size")
        if trunk_input.shape[1] != self.trunk_input_dim:
            raise ValueError("trunk_input feature dimension does not match model trunk_input_dim")
        return trunk_input.to(device=x.device, dtype=x.dtype)

    def branch_representation(self, x, is_training=False):
        return self._encode(
            x,
            self.branch_hidden_layers,
            self.branch_output,
            is_training=is_training,
        )

    def trunk_representation(self, x, trunk_input=None, is_training=False):
        trunk_input = self._prepare_trunk_input(x, trunk_input=trunk_input)
        return self._encode(
            trunk_input,
            self.trunk_hidden_layers,
            self.trunk_output,
            is_training=is_training,
        )

    def forward(self, x, trunk_input=None, is_training=False):
        branch_feature = self.branch_representation(x, is_training=is_training)
        trunk_feature = self.trunk_representation(x, trunk_input=trunk_input, is_training=is_training)
        return torch.sum(branch_feature * trunk_feature, dim=1, keepdim=True) + self.output_bias

    def predict_mc(self, x, mc_samples=50, trunk_input=None):
        if mc_samples <= 0:
            raise ValueError("mc_samples must be positive")

        was_training = self.training
        self.train()
        with torch.no_grad():
            preds = []
            for _ in range(mc_samples):
                preds.append(self.forward(x, trunk_input=trunk_input, is_training=True))
        if was_training:
            self.train()
        else:
            self.eval()

        stacked = torch.stack(preds, dim=0)
        return torch.mean(stacked, dim=0), torch.std(stacked, dim=0, unbiased=False)
