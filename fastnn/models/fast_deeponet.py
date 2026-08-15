import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class FASTDeepONet(nn.Module):
    """
    FAST-style preprocessing paired with a scalar DeepONet head.
    """

    def __init__(
        self,
        p,
        r_bar,
        depth,
        branch_width,
        trunk_width,
        latent_dim,
        dp_mat,
        rs_mat,
        trunk_input_dim=1,
        sparsity=None,
        dropout_rate=0.0,
        fast_variant="full",
        selection_penalty="elementwise",
    ):
        super(FASTDeepONet, self).__init__()

        self.dropout_rate = dropout_rate
        self.latent_dim = latent_dim
        self.trunk_input_dim = trunk_input_dim
        if fast_variant not in ("full", "full_raw_sparse", "factor_only", "sparse_only"):
            raise ValueError("fast_variant must be 'full', 'full_raw_sparse', 'factor_only', or 'sparse_only'")
        self.fast_variant = fast_variant
        # "elementwise": stock clipped-L1 on every Theta entry (prediction-oriented; does not
        #   select whole input variables). "group": group-lasso on Theta columns (L2,1) which
        #   drives entire input variables to zero -> identifiable variable selection.
        if selection_penalty not in ("elementwise", "group"):
            raise ValueError("selection_penalty must be 'elementwise' or 'group'")
        self.selection_penalty = selection_penalty

        self.diversified_projection = nn.Linear(p, r_bar, bias=False)
        dp_matrix_tensor = torch.tensor(np.transpose(dp_mat), dtype=torch.float32)
        self.diversified_projection.weight = nn.Parameter(dp_matrix_tensor, requires_grad=False)

        if rs_mat is not None:
            self.reconstruct = nn.Linear(r_bar, p, bias=False)
            rs_matrix_tensor = torch.tensor(np.transpose(rs_mat), dtype=torch.float32)
            self.reconstruct.weight = nn.Parameter(rs_matrix_tensor, requires_grad=False)
        else:
            self.reconstruct = None

        if sparsity is None:
            sparsity = r_bar
        self.variable_selection = nn.Linear(p, sparsity, bias=False)

        if fast_variant in ("full", "full_raw_sparse"):
            branch_input_dim = r_bar + sparsity
        elif fast_variant == "factor_only":
            branch_input_dim = r_bar
        else:
            branch_input_dim = sparsity

        self.branch_hidden_layers = self._build_hidden_layers(branch_input_dim, branch_width, depth)
        branch_out_dim = branch_width if depth > 0 else branch_input_dim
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

    def branch_input_features(self, x):
        """Deterministic FAST front end before the dropout-bearing encoder."""
        factor_feature = self.diversified_projection(x)
        if self.fast_variant == "factor_only":
            branch_input = factor_feature
        elif self.fast_variant == "sparse_only":
            sparse_feature = self.variable_selection(x)
            branch_input = sparse_feature
        elif self.fast_variant == "full_raw_sparse":
            sparse_feature = self.variable_selection(x)
            branch_input = torch.cat((factor_feature, sparse_feature), dim=1)
        elif self.reconstruct is not None:
            residual = x - self.reconstruct(factor_feature)
            sparse_feature = self.variable_selection(residual)
            branch_input = torch.cat((factor_feature, sparse_feature), dim=1)
        else:
            residual = x
            sparse_feature = self.variable_selection(residual)
            branch_input = torch.cat((factor_feature, sparse_feature), dim=1)
        return branch_input

    def branch_representation_from_features(
            self, branch_input, is_training=False):
        return self._encode(
            branch_input,
            self.branch_hidden_layers,
            self.branch_output,
            is_training=is_training,
        )

    def branch_representation(self, x, is_training=False):
        return self.branch_representation_from_features(
            self.branch_input_features(x),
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

    def forward_from_branch_features(
            self, branch_input, trunk_input=None, is_training=False):
        """Forward pass with the deterministic FAST front end precomputed."""
        branch_feature = self.branch_representation_from_features(
            branch_input, is_training=is_training)
        trunk_feature = self.trunk_representation(
            branch_input,
            trunk_input=trunk_input,
            is_training=is_training,
        )
        return (torch.sum(branch_feature * trunk_feature, dim=1, keepdim=True)
                + self.output_bias)

    def regularization_loss(self, tau, penalize_weights=False):
        if self.fast_variant == "factor_only":
            return self.output_bias.new_tensor(0.0)
        if self.selection_penalty == "group":
            # Group-lasso over Theta columns (one per input variable). No clamp: clamp saturates
            # to zero gradient once a column norm exceeds tau, which makes the penalty inert.
            column_norms = torch.linalg.vector_norm(self.variable_selection.weight, dim=0)
            return torch.sum(column_norms)
        clipped_l1 = torch.clamp(torch.abs(self.variable_selection.weight) / tau, max=1.0)
        if penalize_weights:
            penalty_modules = [
                self.branch_hidden_layers,
                self.trunk_hidden_layers,
                [self.branch_output],
                [self.trunk_output],
            ]
            for module_group in penalty_modules:
                for module in module_group:
                    clipped_l1 = clipped_l1 + 0.001 * torch.sum(torch.abs(module.weight))
        return torch.sum(clipped_l1)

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

    def predict_mc_from_branch_features(
            self, branch_input, mc_samples=50, trunk_input=None):
        if mc_samples <= 0:
            raise ValueError("mc_samples must be positive")

        was_training = self.training
        self.train()
        with torch.no_grad():
            preds = []
            for _ in range(mc_samples):
                preds.append(self.forward_from_branch_features(
                    branch_input,
                    trunk_input=trunk_input,
                    is_training=True,
                ))
        if was_training:
            self.train()
        else:
            self.eval()

        stacked = torch.stack(preds, dim=0)
        return (torch.mean(stacked, dim=0),
                torch.std(stacked, dim=0, unbiased=False))
