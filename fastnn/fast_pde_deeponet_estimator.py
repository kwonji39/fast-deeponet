import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.pde_operator_data import PDEOperatorDataset
from fast_deeponet_estimator import calculate_predefined_matrix, conformal_quantile
from models.fast_deeponet import FASTDeepONet


class ConformalizedFASTDeepONetOperator:
    def __init__(
        self,
        r_bar=8,
        depth=3,
        branch_width=128,
        trunk_width=64,
        latent_dim=64,
        sparsity=None,
        dropout_rate=0.1,
        learning_rate=1e-3,
        num_epoch=100,
        hp_tau=1e-2,
        batch_size=2048,
        alpha=0.1,
        mc_samples=20,
        eps=1e-6,
        conformal_score="adaptive",
        conformal_group="global",
        fast_variant="full",
        selection_penalty="elementwise",
        choice_lambda=None,
        trunk_input_dim=2,
        loader_seed=None,
        perform_calibration=True,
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
        if conformal_score not in ("adaptive", "absolute"):
            raise ValueError("conformal_score must be 'adaptive' or 'absolute'")
        self.conformal_score = conformal_score
        if conformal_group not in ("global", "quadrant", "boundary"):
            raise ValueError("conformal_group must be 'global', 'quadrant', or 'boundary'")
        self.conformal_group = conformal_group
        if fast_variant not in ("full", "full_raw_sparse", "factor_only", "sparse_only"):
            raise ValueError("fast_variant must be 'full', 'full_raw_sparse', 'factor_only', or 'sparse_only'")
        self.fast_variant = fast_variant
        if selection_penalty not in ("elementwise", "group"):
            raise ValueError("selection_penalty must be 'elementwise' or 'group'")
        self.selection_penalty = selection_penalty
        self.trunk_input_dim = trunk_input_dim
        self.loader_seed = loader_seed
        self.perform_calibration = bool(perform_calibration)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.loss_fn = nn.MSELoss()
        self.choice_lambda = choice_lambda or [0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
        self.best_lambda = None
        self.calibration_scores = None
        self.qhat = None
        self.group_qhat = None
        self.calibration_group_labels = None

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
            trunk_input_dim=self.trunk_input_dim,
            sparsity=self.sparsity,
            dropout_rate=self.dropout_rate,
            fast_variant=self.fast_variant,
            selection_penalty=self.selection_penalty,
        ).to(self.device)

    def _make_loader(self, dataset, shuffle=False):
        generator = None
        if shuffle and self.loader_seed is not None:
            generator = torch.Generator()
            generator.manual_seed(int(self.loader_seed))
        return DataLoader(
            dataset,
            batch_size=min(self.batch_size, len(dataset)),
            shuffle=shuffle,
            generator=generator,
        )

    @staticmethod
    def _branch_matrix_from_samples(samples):
        return np.stack([sample["branch_input"] for sample in samples], axis=0)

    def _train_one_epoch(self, data_loader, model, optimizer, reg_lambda, reg_tau):
        model.train()
        loss_sum = 0.0
        for branch_x, coords, targets in data_loader:
            branch_x = branch_x.to(self.device)
            coords = coords.to(self.device)
            targets = targets.to(self.device)
            pred = model(branch_x, trunk_input=coords, is_training=True)
            loss = self.loss_fn(pred, targets)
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
            for branch_x, coords, targets in data_loader:
                branch_x = branch_x.to(self.device)
                coords = coords.to(self.device)
                targets = targets.to(self.device)
                pred = model(branch_x, trunk_input=coords, is_training=False)
                loss_sum += self.loss_fn(pred, targets).item()
        return loss_sum / len(data_loader)

    def _fit_candidate(self, train_dataset, valid_dataset, reg_lambda):
        branch_matrix = self._branch_matrix_from_samples(train_dataset.samples)
        self.dp_matrix, self.rs_matrix = calculate_predefined_matrix(branch_matrix, self.r_bar)

        model = self._build_model(branch_matrix.shape[1])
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
            self._train_one_epoch(train_loader, model, optimizer, reg_lambda, anneal_tau)
            scheduler.step()
            valid_mse = self._evaluate_mse(valid_loader, model)
            if valid_mse < best_valid:
                best_valid = valid_mse
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        return best_valid, model, copy.deepcopy(self.dp_matrix), copy.deepcopy(self.rs_matrix)

    def fit(self, train_dataset, valid_tune_dataset, valid_calib_dataset):
        best_valid = float("inf")
        best_model = None
        best_lambda = None
        best_dp = None
        best_rs = None

        candidate_lambdas = [0.0] if self.fast_variant == "factor_only" else self.choice_lambda
        for reg_lambda in candidate_lambdas:
            valid_error, model, dp_matrix, rs_matrix = self._fit_candidate(
                train_dataset,
                valid_tune_dataset,
                reg_lambda,
            )
            if valid_error < best_valid:
                best_valid = valid_error
                best_model = model
                best_lambda = reg_lambda
                best_dp = dp_matrix
                best_rs = rs_matrix

        self.model = best_model
        self.best_lambda = best_lambda
        self.best_tune_mse = best_valid
        self.dp_matrix = best_dp
        self.rs_matrix = best_rs
        if self.perform_calibration:
            self._calibrate(valid_calib_dataset)
        print(
            f"(FAST-PDE-DeepONet) best lambda = {best_lambda}, "
            f"tune mse = {best_valid}, conformal qhat = {self.qhat}",
            flush=True,
        )
        return self

    def _predict_loader_mc(
            self, data_loader, mc_samples=None, precomputed_frontend=False):
        mc_samples = mc_samples or self.mc_samples
        all_mean = []
        all_std = []
        all_targets = []
        with torch.no_grad():
            for branch_x, coords, targets in data_loader:
                branch_x = branch_x.to(self.device)
                coords = coords.to(self.device)
                if precomputed_frontend:
                    mean, std = self.model.predict_mc_from_branch_features(
                        branch_x,
                        mc_samples=mc_samples,
                        trunk_input=coords,
                    )
                else:
                    mean, std = self.model.predict_mc(
                        branch_x,
                        mc_samples=mc_samples,
                        trunk_input=coords,
                    )
                all_mean.append(mean.detach().cpu().numpy().reshape(-1))
                all_std.append(std.detach().cpu().numpy().reshape(-1))
                all_targets.append(targets.detach().cpu().numpy().reshape(-1))
        return (
            np.concatenate(all_mean, axis=0),
            np.concatenate(all_std, axis=0),
            np.concatenate(all_targets, axis=0),
        )

    def _dataset_with_cached_frontend(self, dataset):
        """Cache deterministic FAST features once per operator field."""
        branch_matrix = np.stack([
            sample["branch_input"] for sample in dataset.samples
        ], axis=0)
        branch_tensor = torch.as_tensor(
            branch_matrix, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            cached = self.model.branch_input_features(
                branch_tensor).detach().cpu().numpy()
        cached_samples = []
        for sample, feature in zip(dataset.samples, cached):
            cached_sample = dict(sample)
            cached_sample["branch_input"] = feature.astype(
                np.float32, copy=False)
            cached_samples.append(cached_sample)
        cached_dataset = PDEOperatorDataset(cached_samples)
        cached_dataset.index = list(dataset.index)
        return cached_dataset

    @staticmethod
    def _coords_from_dataset(dataset):
        return np.stack(
            [dataset.samples[sample_idx]["coords"][coord_idx] for sample_idx, coord_idx in dataset.index],
            axis=0,
        )

    def _group_labels(self, coords):
        if self.conformal_group == "global":
            return np.zeros(coords.shape[0], dtype=np.int64)
        x_coord = coords[:, 0]
        y_coord = coords[:, 1]
        if self.conformal_group == "quadrant":
            return (x_coord >= 0.5).astype(np.int64) + 2 * (y_coord >= 0.5).astype(np.int64)
        boundary_mask = (
            (x_coord <= 0.1)
            | (x_coord >= 0.9)
            | (y_coord <= 0.1)
            | (y_coord >= 0.9)
        )
        return boundary_mask.astype(np.int64)

    def _score_from_prediction(self, targets, mean, std):
        residual = np.abs(targets - mean)
        if self.conformal_score == "adaptive":
            return residual / (std + self.eps)
        return residual

    def _calibrate(self, calibration_dataset):
        cached_calibration = self._dataset_with_cached_frontend(
            calibration_dataset)
        calib_loader = self._make_loader(cached_calibration, shuffle=False)
        calib_mean, calib_std, calib_targets = self._predict_loader_mc(
            calib_loader,
            mc_samples=self.mc_samples,
            precomputed_frontend=True,
        )
        self.calibration_scores = self._score_from_prediction(calib_targets, calib_mean, calib_std)
        self.qhat = conformal_quantile(self.calibration_scores, self.alpha)
        calib_coords = self._coords_from_dataset(calibration_dataset)
        group_labels = self._group_labels(calib_coords)
        self.calibration_group_labels = group_labels
        self.group_qhat = {}
        for group_id in np.unique(group_labels):
            group_scores = self.calibration_scores[group_labels == group_id]
            self.group_qhat[int(group_id)] = conformal_quantile(group_scores, self.alpha)

    def evaluate(self, dataset, alpha=None, mc_samples=None):
        if self.model is None:
            raise ValueError("Please first fit the model")

        alpha = self.alpha if alpha is None else alpha
        cached_dataset = self._dataset_with_cached_frontend(dataset)
        loader = self._make_loader(cached_dataset, shuffle=False)
        pred_mean, pred_std, targets = self._predict_loader_mc(
            loader,
            mc_samples=mc_samples,
            precomputed_frontend=True,
        )
        qhat = self.qhat if alpha == self.alpha else conformal_quantile(self.calibration_scores, alpha)
        coords = self._coords_from_dataset(dataset)
        group_labels = self._group_labels(coords)
        if self.conformal_score == "adaptive":
            radius = qhat * (pred_std + self.eps)
        else:
            radius = np.full_like(pred_mean, qhat, dtype=np.float64)
        if self.conformal_group != "global":
            radius = np.zeros_like(pred_mean, dtype=np.float64)
            for group_id in np.unique(group_labels):
                mask = group_labels == group_id
                if alpha == self.alpha:
                    group_qhat = self.group_qhat.get(int(group_id), self.qhat)
                else:
                    group_scores = self.calibration_scores[self.calibration_group_labels == group_id]
                    group_qhat = conformal_quantile(group_scores, alpha) if group_scores.size else qhat
                if self.conformal_score == "adaptive":
                    radius[mask] = group_qhat * (pred_std[mask] + self.eps)
                else:
                    radius[mask] = group_qhat
        lower = pred_mean - radius
        upper = pred_mean + radius
        mse = float(np.mean(np.square(pred_mean - targets)))
        coverage = float(np.mean(np.logical_and(targets >= lower, targets <= upper)))
        width = float(np.mean(upper - lower))
        group_metrics = {}
        covered = np.logical_and(targets >= lower, targets <= upper)
        for group_id in np.unique(group_labels):
            mask = group_labels == group_id
            group_metrics[int(group_id)] = {
                "coverage": float(np.mean(covered[mask])),
                "avg_width": float(np.mean((upper - lower)[mask])),
                "n_points": int(np.sum(mask)),
            }
        return {
            "mse": mse,
            "coverage": coverage,
            "avg_width": width,
            "group_metrics": group_metrics,
            "mean": pred_mean,
            "std": pred_std,
            "target": targets,
            "lower": lower,
            "upper": upper,
        }
