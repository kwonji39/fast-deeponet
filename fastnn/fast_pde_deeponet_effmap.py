"""Penalty on a row-normalized effective residual-input map.

Forward map and training dynamics are EXACTLY the stock FAST-DeepONet (at
lambda = 0 this estimator coincides with stock FAST at lambda = 0); only the
penalty argument changes. With H_z the residual-input column block of the
first branch hidden layer, the penalized object is

    M = H_z Theta                         (first-layer residual-feature map)
    G = M (I - Q Q^T)                    (effective raw-input map)
    G_hat[i, :] = G[i, :] / ||G[i, :]||  (for nonzero rows)

The piecewise normalization is exactly zero-homogeneous for every nonzero
row.  Unlike ``m / (||m|| + eps)``, it cannot be driven to zero by shrinking
one ReLU layer and inversely scaling the next.  Projecting through the actual
orthogonal residual also removes directions that never affect predictions.

The resulting directional penalty is invariant under the positive scaling
gauges audited here:
Theta -> c Theta with H_z -> H_z/c (M unchanged), the layer rescaling
H_f,H_z,b -> a(.) with K -> K/a (M -> aM, rows renormalized), and the per-unit
gauge row_i -> alpha_i row_i with K column i -> /alpha_i (M -> diag(alpha) M,
rows renormalized). Penalties are dimension- and slope-matched as in the v2
pilot so clipped and ordinary L1 share one lambda grid:

    clipped:  (1/(w p))     sum min(|M_tilde|/tau, 1)
    l1:       (1/(w p tau)) sum |M_tilde|

Spectral preprocessing uses the rank-safe float64 SVD (v2); the factor width
follows the effective rank. Stock implementations are untouched.
"""

import copy

import torch

from fast_pde_deeponet_estimator import ConformalizedFASTDeepONetOperator
from spectral_preprocessing_v2 import calculate_predefined_matrix_svd


def effective_map(model, project_residual=True):
    """Return the first-layer map from raw residual coordinates.

    For the full residual model, the forward path applies
    ``Theta (I - Q Q^T)``.  Returning ``H_z Theta`` alone leaves arbitrary
    factor-subspace components in the diagnostic and penalty even though
    those components are annihilated by the forward residual.
    """
    if model.fast_variant == "factor_only":
        return None
    offset = (0 if model.fast_variant == "sparse_only"
              else model.diversified_projection.weight.shape[0])
    hz = model.branch_hidden_layers[0].weight[:, offset:]
    theta = model.variable_selection.weight
    if (project_residual and model.fast_variant == "full"
            and model.reconstruct is not None):
        theta = theta - (
            theta @ model.reconstruct.weight
        ) @ model.diversified_projection.weight
    return hz @ theta


def exact_row_normalize(m):
    """Normalize nonzero rows without an additive epsilon.

    Zero rows are mapped to zero with finite gradients.  For any positive
    diagonal row scaling D and nonzero rows, normalize(D @ m) equals
    normalize(m) up to floating-point roundoff.
    """
    row_norms = torch.linalg.vector_norm(m, dim=1, keepdim=True)
    denom = torch.where(
        row_norms > 0,
        row_norms,
        torch.ones_like(row_norms),
    )
    return m / denom


def normalized_effective_map(model, project_residual=True):
    m = effective_map(model, project_residual=project_residual)
    if m is None:
        return None
    return exact_row_normalize(m)


def effmap_penalty(model, tau, kind, project_residual=True):
    m = normalized_effective_map(
        model, project_residual=project_residual)
    if m is None:
        return model.output_bias.new_tensor(0.0)
    w, p = m.shape
    if kind == "l1":
        return torch.sum(torch.abs(m)) / (w * p * tau)
    return torch.sum(torch.clamp(torch.abs(m) / tau, max=1.0)) / (w * p)


class EffMapFASTOperator(ConformalizedFASTDeepONetOperator):
    def __init__(self, penalty_kind="clipped", project_residual=True,
                 **kwargs):
        super().__init__(**kwargs)
        if penalty_kind not in ("clipped", "l1"):
            raise ValueError("penalty_kind must be 'clipped' or 'l1'")
        self.penalty_kind = penalty_kind
        self.project_residual = bool(project_residual)
        self.preproc_info = None
        self.best_tune_mse = None

    def _train_one_epoch(self, data_loader, model, optimizer, reg_lambda, reg_tau):
        model.train()
        loss_sum = 0.0
        for branch_x, coords, targets in data_loader:
            branch_x = branch_x.to(self.device)
            coords = coords.to(self.device)
            targets = targets.to(self.device)
            pred = model(branch_x, trunk_input=coords, is_training=True)
            loss = self.loss_fn(pred, targets)
            if reg_lambda > 0:
                loss = loss + reg_lambda * effmap_penalty(
                    model, reg_tau, self.penalty_kind,
                    project_residual=self.project_residual)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        return loss_sum / len(data_loader)

    def _fit_candidate(self, train_dataset, valid_dataset, reg_lambda):
        branch_matrix = self._branch_matrix_from_samples(train_dataset.samples)
        self.dp_matrix, self.rs_matrix, self.preproc_info = \
            calculate_predefined_matrix_svd(branch_matrix, self.r_bar,
                                            return_info=True)
        r_requested = self.r_bar
        self.r_bar = self.preproc_info["r_eff"]   # model width follows r_eff
        model = self._build_model(branch_matrix.shape[1])
        self.r_bar = r_requested

        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
        train_loader = self._make_loader(train_dataset, shuffle=True)
        valid_loader = self._make_loader(valid_dataset, shuffle=False)

        best_valid = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        anneal_rate = 0.0
        if self.num_epoch > 0:
            anneal_rate = (self.hp_tau * 10 - self.hp_tau) / self.num_epoch
        anneal_tau = self.hp_tau * 10
        for _ in range(self.num_epoch):
            anneal_tau = max(self.hp_tau, anneal_tau - anneal_rate)
            self._train_one_epoch(train_loader, model, optimizer, reg_lambda,
                                  anneal_tau)
            scheduler.step()
            valid_mse = self._evaluate_mse(valid_loader, model)
            if valid_mse < best_valid:
                best_valid = valid_mse
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        return best_valid, model, copy.deepcopy(self.dp_matrix), \
            copy.deepcopy(self.rs_matrix)
