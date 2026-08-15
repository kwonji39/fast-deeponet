import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from fast_deeponet_estimator import conformal_quantile
from models.plain_deeponet import PlainDeepONet


class ConformalizedPlainDeepONetOperator:
    def __init__(
        self,
        depth=3,
        branch_width=128,
        trunk_width=64,
        latent_dim=64,
        dropout_rate=0.1,
        learning_rate=1e-3,
        num_epoch=100,
        batch_size=2048,
        alpha=0.1,
        mc_samples=20,
        eps=1e-6,
        conformal_score="adaptive",
        conformal_group="global",
        trunk_input_dim=2,
        loader_seed=None,
        perform_calibration=True,
    ):
        self.model = None
        self.depth = depth
        self.branch_width = branch_width
        self.trunk_width = trunk_width
        self.latent_dim = latent_dim
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.num_epoch = num_epoch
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
        self.trunk_input_dim = trunk_input_dim
        self.loader_seed = loader_seed
        self.perform_calibration = bool(perform_calibration)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.loss_fn = nn.MSELoss()
        self.calibration_scores = None
        self.qhat = None
        self.group_qhat = None
        self.calibration_group_labels = None
        self.model_label = "Plain-DeepONet"

    def _build_model(self, p):
        return PlainDeepONet(
            p=p,
            depth=self.depth,
            branch_width=self.branch_width,
            trunk_width=self.trunk_width,
            latent_dim=self.latent_dim,
            trunk_input_dim=self.trunk_input_dim,
            dropout_rate=self.dropout_rate,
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

    def _train_one_epoch(self, data_loader, model, optimizer):
        model.train()
        loss_sum = 0.0
        for branch_x, coords, targets in data_loader:
            branch_x = branch_x.to(self.device)
            coords = coords.to(self.device)
            targets = targets.to(self.device)
            pred = model(branch_x, trunk_input=coords, is_training=True)
            loss = self.loss_fn(pred, targets)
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

    def fit(self, train_dataset, valid_tune_dataset, valid_calib_dataset):
        branch_matrix = self._branch_matrix_from_samples(train_dataset.samples)
        model = self._build_model(branch_matrix.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
        train_loader = self._make_loader(train_dataset, shuffle=True)
        valid_loader = self._make_loader(valid_tune_dataset, shuffle=False)

        best_valid = float("inf")
        best_state = copy.deepcopy(model.state_dict())

        for _ in range(self.num_epoch):
            self._train_one_epoch(train_loader, model, optimizer)
            scheduler.step()
            valid_mse = self._evaluate_mse(valid_loader, model)
            if valid_mse < best_valid:
                best_valid = valid_mse
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        self.model = model
        self.best_tune_mse = best_valid
        if self.perform_calibration:
            self._calibrate(valid_calib_dataset)
        print(
            f"({self.model_label}) tune mse = {best_valid}, conformal qhat = {self.qhat}",
            flush=True,
        )
        return self

    def _predict_loader_mc(self, data_loader, mc_samples=None):
        mc_samples = mc_samples or self.mc_samples
        all_mean = []
        all_std = []
        all_targets = []
        with torch.no_grad():
            for branch_x, coords, targets in data_loader:
                branch_x = branch_x.to(self.device)
                coords = coords.to(self.device)
                mean, std = self.model.predict_mc(branch_x, mc_samples=mc_samples, trunk_input=coords)
                all_mean.append(mean.detach().cpu().numpy().reshape(-1))
                all_std.append(std.detach().cpu().numpy().reshape(-1))
                all_targets.append(targets.detach().cpu().numpy().reshape(-1))
        return (
            np.concatenate(all_mean, axis=0),
            np.concatenate(all_std, axis=0),
            np.concatenate(all_targets, axis=0),
        )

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
        calib_loader = self._make_loader(calibration_dataset, shuffle=False)
        calib_mean, calib_std, calib_targets = self._predict_loader_mc(calib_loader, mc_samples=self.mc_samples)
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
        loader = self._make_loader(dataset, shuffle=False)
        pred_mean, pred_std, targets = self._predict_loader_mc(loader, mc_samples=mc_samples)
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
