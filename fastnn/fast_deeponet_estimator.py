import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.fast_data import RegressionDataset
from models.fast_deeponet import FASTDeepONet

try:
    from scipy.sparse.linalg import eigsh as largest_eigsh
except ImportError:  # pragma: no cover
    from scipy.sparse.linalg.eigen.arpack import eigsh as largest_eigsh


def calculate_predefined_matrix(unlabelled_x, r_bar):
    n, p = np.shape(unlabelled_x)
    effective_r = min(r_bar, p)
    if n <= 1:
        rng = np.random.default_rng(0)
        dp_matrix = rng.standard_normal((p, effective_r)).astype(np.float32) / np.sqrt(p)
    elif n <= p:
        gram = np.matmul(unlabelled_x, np.transpose(unlabelled_x))
        gram_rank = min(effective_r, n - 1)
        if gram_rank <= 0:
            raise ValueError("Need at least two samples to estimate factor structure")
        eigen_values, eigen_vectors_small = largest_eigsh(gram, gram_rank, which='LM')
        eigen_values = np.maximum(eigen_values, 1e-12)
        feature_vectors = np.matmul(np.transpose(unlabelled_x), eigen_vectors_small)
        feature_vectors = feature_vectors / np.sqrt(eigen_values.reshape(1, -1))
        norms = np.linalg.norm(feature_vectors, axis=0, keepdims=True)
        feature_vectors = feature_vectors / np.maximum(norms, 1e-12)
        if gram_rank < effective_r:
            rng = np.random.default_rng(0)
            extra = rng.standard_normal((p, effective_r - gram_rank))
            extra = extra / np.maximum(np.linalg.norm(extra, axis=0, keepdims=True), 1e-12)
            feature_vectors = np.concatenate([feature_vectors, extra], axis=1)
        dp_matrix = feature_vectors / np.sqrt(p)
    else:
        cov_mat = np.matmul(np.transpose(unlabelled_x), unlabelled_x)
        _, eigen_vectors = largest_eigsh(cov_mat, effective_r, which='LM')
        dp_matrix = eigen_vectors / np.sqrt(p)
    estimate_f = np.matmul(unlabelled_x, dp_matrix)
    cov_f_mat = np.matmul(np.transpose(estimate_f), estimate_f)
    cov_fx_mat = np.matmul(np.transpose(estimate_f), unlabelled_x)
    rs_matrix = np.matmul(np.linalg.pinv(cov_f_mat), cov_fx_mat)
    return dp_matrix, rs_matrix


def conformal_quantile(scores, alpha):
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    flattened = np.sort(np.reshape(scores, (-1,)))
    if flattened.size == 0:
        raise ValueError("scores must not be empty")
    rank = int(np.ceil((flattened.size + 1) * (1 - alpha)))
    rank = min(max(rank, 1), flattened.size)
    return float(flattened[rank - 1])


class ConformalizedFASTDeepONet:
    def __init__(
        self,
        r_bar=4,
        depth=3,
        branch_width=32,
        trunk_width=16,
        latent_dim=16,
        sparsity=None,
        dropout_rate=0.1,
        learning_rate=1e-3,
        num_epoch=300,
        hp_tau=1e-1,
        batch_size=None,
        alpha=0.1,
        mc_samples=50,
        eps=1e-6,
        choice_lambda=None,
    ):
        self.model = None
        self.dp_matrix = None
        self.rs_matrix = None
        self.r_bar = r_bar
        self.depth = depth
        self.branch_width = branch_width
        self.trunk_width = trunk_width
        self.latent_dim = latent_dim
        self.sparsity = sparsity if sparsity is not None else r_bar
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.num_epoch = num_epoch
        self.hp_tau = hp_tau
        self.batch_size = batch_size
        self.alpha = alpha
        self.mc_samples = mc_samples
        self.eps = eps
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.loss_fn = nn.MSELoss()
        self.choice_lambda = choice_lambda or [
            0.5,
            0.2,
            0.1,
            0.05,
            0.02,
            0.01,
            0.005,
            0.002,
            0.001,
            0.0005,
            0.0002,
            0.0001,
        ]
        self.choice_large_lambda = [0.2, 0.5, 1.0]
        self.choice_small_lambda = [0.001, 0.0005, 0.0002, 0.0001]
        self.best_lambda = None
        self.calibration_scores = None
        self.qhat = None

    @staticmethod
    def _column_vector(y):
        return np.reshape(y, (np.shape(y)[0], 1))

    @staticmethod
    def _split_validation_set(valid_x, valid_y):
        n_valid = np.shape(valid_x)[0]
        if n_valid < 2:
            raise ValueError("validation split must have at least 2 rows")
        split_idx = n_valid // 2
        if split_idx == 0 or split_idx == n_valid:
            raise ValueError("validation split must produce tune and calibration subsets")
        return (
            valid_x[:split_idx, :],
            valid_y[:split_idx],
            valid_x[split_idx:, :],
            valid_y[split_idx:],
        )

    def _make_dataloader(self, x, y, shuffle=False):
        batch_size = self.batch_size or max(1, np.shape(x)[0] // 4)
        dataset = RegressionDataset(x, self._column_vector(y))
        return DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=shuffle)

    def _build_model(self, p):
        return FASTDeepONet(
            p=p,
            r_bar=self.r_bar,
            depth=self.depth,
            branch_width=self.branch_width,
            trunk_width=self.trunk_width,
            latent_dim=self.latent_dim,
            dp_mat=self.dp_matrix,
            rs_mat=self.rs_matrix,
            sparsity=self.sparsity,
            dropout_rate=self.dropout_rate,
        ).to(self.device)

    def _train_one_epoch(self, data_loader, model, optimizer, reg_lambda, reg_tau):
        model.train()
        loss_sum = 0.0
        for x, y in data_loader:
            x = x.to(self.device)
            y = y.to(self.device)
            pred = model(x, is_training=True)
            loss = self.loss_fn(pred, y)
            if reg_lambda is not None and reg_tau is not None:
                loss = loss + reg_lambda * model.regularization_loss(reg_tau)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        return loss_sum / len(data_loader)

    def _evaluate_mse(self, data_loader, model):
        model.eval()
        loss_sum = 0.0
        with torch.no_grad():
            for x, y in data_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                pred = model(x, is_training=False)
                loss_sum += self.loss_fn(pred, y).item()
        return loss_sum / len(data_loader)

    def _fit_candidate(self, train_data, valid_tune_data, reg_lambda):
        train_x, train_y = train_data
        valid_tune_x, valid_tune_y = valid_tune_data

        model = self._build_model(np.shape(train_x)[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)

        train_loader = self._make_dataloader(train_x, train_y, shuffle=True)
        valid_loader = self._make_dataloader(valid_tune_x, valid_tune_y, shuffle=False)

        best_valid = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        anneal_rate = 0.0
        if self.num_epoch > 0:
            anneal_rate = (self.hp_tau * 10 - self.hp_tau) / self.num_epoch
        anneal_tau = self.hp_tau * 10

        for _ in range(self.num_epoch):
            anneal_tau = max(self.hp_tau, anneal_tau - anneal_rate)
            self._train_one_epoch(train_loader, model, optimizer, reg_lambda, anneal_tau)
            scheduler.step()
            valid_mse = self._evaluate_mse(valid_loader, model)
            if valid_mse < best_valid:
                best_valid = valid_mse
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        return best_valid, model

    def _select_best_model(self, train_data, valid_tune_data, candidate_lambda):
        best_valid = float("inf")
        best_lambda = None
        best_model = None

        for reg_lambda in candidate_lambda:
            valid_error, model = self._fit_candidate(train_data, valid_tune_data, reg_lambda)
            if valid_error < best_valid:
                best_valid = valid_error
                best_lambda = reg_lambda
                best_model = model
        return best_valid, best_lambda, best_model

    def fit(self, train, valid_tune, valid_calib):
        train_x, train_y = train
        valid_tune_x, valid_tune_y = valid_tune
        valid_calib_x, valid_calib_y = valid_calib

        self.dp_matrix, self.rs_matrix = calculate_predefined_matrix(train_x, self.r_bar)
        best_valid, best_lambda, best_model = self._select_best_model(
            (train_x, train_y),
            (valid_tune_x, valid_tune_y),
            self.choice_lambda,
        )

        refinement_grid = None
        if len(self.choice_lambda) > 1 and best_lambda == self.choice_lambda[0]:
            refinement_grid = self.choice_large_lambda
        elif len(self.choice_lambda) > 1 and best_lambda == self.choice_lambda[-1]:
            refinement_grid = self.choice_small_lambda

        if refinement_grid is not None:
            refined_valid, refined_lambda, refined_model = self._select_best_model(
                (train_x, train_y),
                (valid_tune_x, valid_tune_y),
                refinement_grid,
            )
            if refined_valid < best_valid:
                best_valid = refined_valid
                best_lambda = refined_lambda
                best_model = refined_model

        self.model = best_model
        self.best_lambda = best_lambda
        self._calibrate((valid_calib_x, valid_calib_y))
        print(
            f"(FAST-DeepONet Estimator) best lambda = {best_lambda}, "
            f"tune mse = {best_valid}, conformal qhat = {self.qhat}"
        )
        return self

    def _calibrate(self, calibration_data):
        calib_x, calib_y = calibration_data
        calib_mean, calib_std = self.predict_mc(calib_x, mc_samples=self.mc_samples)
        calib_y = np.reshape(calib_y, (-1,))
        self.calibration_scores = np.abs(calib_y - calib_mean) / (calib_std + self.eps)
        self.qhat = conformal_quantile(self.calibration_scores, self.alpha)

    def predict_mc(self, x, mc_samples=None):
        if self.model is None:
            raise ValueError("Please first fit the model")

        mc_samples = mc_samples or self.mc_samples
        x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)
        mean, std = self.model.predict_mc(x_tensor, mc_samples=mc_samples)
        return (
            mean.detach().cpu().numpy().reshape(-1),
            std.detach().cpu().numpy().reshape(-1),
        )

    def predict(self, x, mc_samples=None):
        pred_mean, _ = self.predict_mc(x, mc_samples=mc_samples)
        return pred_mean

    def predict_interval(self, test_x, alpha=None, mc_samples=None):
        if self.calibration_scores is None:
            raise ValueError("Please first fit and calibrate the model")

        alpha = self.alpha if alpha is None else alpha
        pred_mean, pred_std = self.predict_mc(test_x, mc_samples=mc_samples)
        qhat = self.qhat if alpha == self.alpha else conformal_quantile(self.calibration_scores, alpha)
        radius = qhat * (pred_std + self.eps)
        return pred_mean, pred_mean - radius, pred_mean + radius

    def fit_and_predict(self, x, y, valid_x, valid_y, test_x):
        valid_tune_x, valid_tune_y, valid_calib_x, valid_calib_y = self._split_validation_set(valid_x, valid_y)
        self.fit(
            (x, y),
            (valid_tune_x, valid_tune_y),
            (valid_calib_x, valid_calib_y),
        )
        return self.predict(test_x, mc_samples=self.mc_samples)
