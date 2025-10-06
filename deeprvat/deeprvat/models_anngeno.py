import logging
import numpy as np
import sys
from pprint import pprint
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import pytorch_lightning as lt
from pytorch_lightning.callbacks import ModelSummary

from deeprvat.metrics import (
    PearsonCorr,
    PearsonCorrTorch,
    RSquared,
    AveragePrecisionWithLogits,
)

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s",
    # level="INFO",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

METRICS = {
    "Huber": nn.SmoothL1Loss,
    "MAE": nn.L1Loss,
    "MSE": nn.MSELoss,
    "RSquared": RSquared,
    "PearsonCorr": PearsonCorr,
    "PearsonCorrTorch": PearsonCorrTorch,
    "BCEWithLogits": nn.BCEWithLogitsLoss,
    "AveragePrecisionWithLogits": AveragePrecisionWithLogits,
}


def get_hparam(module: lt.LightningModule, param: str, default: Any):
    if hasattr(module.hparams, param):
        return getattr(module.hparams, param)
    else:
        return default


class BaseModel(lt.LightningModule):
    """
    Base class containing functions that will be called by PyTorch Lightning in the
    background by default.
    """

    def __init__(
        self,
        config: dict,
        n_annotations: int,
        n_covariates: int,
        n_genes: Dict[str, int],
        # n_phenotypes: int,
        # training_regions: Optional[Dict[str, np.ndarray]],
        # regions: List,
        agg_only: bool = False,
        stage: str = "train",
        **kwargs,
    ):
        """
        Initializes BaseModel.

        :param config: Represents the content of config.yaml.
        :type config: dict
        :param n_annotations: Contains the number of annotations used for each phenotype.
        :type n_annotations: Dict[str, int]
        :param n_covariates: Contains the number of covariates used for each phenotype.
        :type n_covariates: Dict[str, int]
        :param n_genes: Contains the number of genes used for each phenotype.
        :type n_genes: Dict[str, int]
        :param phenotypes: Contains the phenotypes used during training.
        :type phenotypes: List[str]
        :param stage: Contains a prefix indicating the dataset the model is operating on. Defaults to "train". (optional)
        :type stage: str
        :param kwargs: Additional keyword arguments.
        """
        super().__init__()
        # caution changed the order here (used to be first kwargs then config)
        # have to check if this is an issue!!
        self.save_hyperparameters(config)
        self.save_hyperparameters(kwargs)
        self.save_hyperparameters(
            "n_annotations",
            "n_covariates",
            "n_genes",
            # "n_phenotypes",
            # "training_regions",
            "agg_only",
            "stage",
        )
        self.metric_fns = {
            name: METRICS[name](
                reduction="none"
            )  # TODO: Not all metrics support reduction arg
            for name in self.hparams.metrics["all"]
        }

        self.objective_mode = self.hparams.metrics.get("objective_mode", "min")
        if self.objective_mode == "max":
            self.best_objective = float("-inf")
            self.objective_operation = max
        elif self.objective_mode == "min":
            self.best_objective = float("inf")
            self.objective_operation = min
        else:
            raise ValueError("Unknown objective_mode configuration parameter")

        self.validation_step_outputs = []

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        Function used to setup an optimizer and scheduler by their
        parameters which are specified in config
        """
        optimizer_config = self.hparams["optimizer"]
        optimizer_class = getattr(torch.optim, optimizer_config["type"])
        optimizer = optimizer_class(
            self.parameters(), **optimizer_config.get("config", {})
        )
        logger.info(f"Using optimizer: {optimizer}")

        lrsched_config = optimizer_config.get("lr_scheduler", None)
        if lrsched_config is not None:
            lr_scheduler_class = getattr(
                torch.optim.lr_scheduler, lrsched_config["type"]
            )
            lr_scheduler = lr_scheduler_class(optimizer, **lrsched_config["config"])

            if lrsched_config["type"] == "ReduceLROnPlateau":
                return {
                    "optimizer": optimizer,
                    "lr_scheduler": lr_scheduler,
                    "monitor": lrsched_config["monitor"],
                }
            else:
                return [optimizer], [lr_scheduler]
        else:
            return optimizer

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """
        Training step using torch.vmap for vectorized phenotype metric calculation,
        optimized for stacked y_pred, y_true, and phenotype_mask of shape [n_samples, n_phenotypes].
        """
        # if torch.cuda.is_available():
        #         mem_before_forward = torch.cuda.memory_allocated()
        #         mem_before_reserved = torch.cuda.memory_reserved()
        #         print(f"Memory all train step start: {mem_before_forward / (1024**3)} GB")
        #         print(f"Memory reserved all train step start: {mem_before_reserved / (1024**3)} GB")

        y_pred = self(batch)  # tensor of shape [n_samples, n_phenotypes]
        # if torch.cuda.is_available():
        #         mem_before_forward = torch.cuda.memory_allocated()
        #         mem_before_reserved = torch.cuda.memory_reserved()
        #         print(f"Memory all train step done: {mem_before_forward / (1024**3)} GB")
        #         print(f"Memory reserved all train step done: {mem_before_reserved / (1024**3)} GB")
        # import ipdb;ipdb.set_trace()
        # b_pred = self.agg_model(batch)
        results = dict()
        y_true = batch[
            "phenotypes"
        ]  # (n_samples, n_phenos) - should now be [n_samples, n_phenotypes]
        phenotype_mask = batch[
            "phenotype_mask"
        ]  # (n_samples, n_phenos) - should now be [n_samples, n_phenotypes]

        for name, fn in self.metric_fns.items():
            # Define the function to be vmapped (metric calculation for a single phenotype *column*)
            def metric_fn_single_phenotype_column(
                preds_pheno_col, true_pheno_col, mask_pheno_col
            ):
                # Apply mask to select valid true and predicted values
                masked_true_pheno = torch.nan_to_num(true_pheno_col, nan=0.0)
                masked_preds_pheno = preds_pheno_col * mask_pheno_col

                if (
                    masked_true_pheno.numel() > 0
                ):  # Check for valid values after masking
                    unreduced_loss = fn(masked_preds_pheno, masked_true_pheno)
                    return unreduced_loss.sum() / mask_pheno_col.sum()
                else:
                    return torch.tensor(
                        np.inf, device=true_pheno_col.device
                    )  # Handle no valid values

            # Vectorize the metric calculation across phenotypes (columns) using vmap
            # in_dims=(1, 1, 1): Map over dimension 1 (phenotype dimension) of all inputs
            vectorized_metric_fn = torch.vmap(
                metric_fn_single_phenotype_column, in_dims=(1, 1, 1), out_dims=0
            )

            # Calculate metric values for all phenotypes in a vectorized manner
            # Pass y_pred, y_true, phenotype_mask directly. vmap will iterate over dim=1.
            metric_values = vectorized_metric_fn(
                y_pred, y_true, phenotype_mask
            )  # Shape (n_phenos,)

            # Compute mean across phenotypes
            results[name] = torch.mean(metric_values)
            self.log(f"train_{name}", results[name])

        ## correlation loss doesn't seem to work so commenting it out to save time
        # all_corrs = []
        # # TODO think about normalization
        # b_pred = (b_pred - b_pred.mean(0, keepdim=True)) / (b_pred.std(0, keepdim=True) + 1e-6)
        # for i, p in enumerate(self.phenotypes):
        #     this_b = b_pred[:, self.training_regions_mask[i]][
        #         batch['phenotype_mask'][:, i]
        #     ]
        #     this_y = y_true[:, i][batch['phenotype_mask'][:, i]]
        #     stacked_tensors = torch.cat([this_b, this_y.unsqueeze(1)], dim=1)
        #     full_corr_matrix = torch.corrcoef(stacked_tensors.T)
        #     corrs = full_corr_matrix[:-1, -1]
        #     corrs = corrs**2
        #     # corrs = torch.abs(full_corr_matrix[:-1, -1])
        #     all_corrs.append(corrs)
        # all_corrs = torch.cat(all_corrs)

        # name = "avg_correlation"
        # results[name] = all_corrs.mean(dim=0) #TODO make correlation negative or change adam direction
        # self.log(f"train_{name}", results[name])
        loss = results[self.hparams.metrics["loss"]]
        if torch.isnan(loss):
            logger.debug("NaNs found in training loss")
            raise RuntimeError("NaNs found in training loss")

        return loss

    def validation_step(self, batch: dict, batch_idx: int):
        """
        Validation step adapted for stacked y_pred [n_samples, n_phenotypes].
        """
        # print(f"Validation step {batch_idx} started, {batch['genotypes'].shape}")
        b_pred = self.agg_model(batch)
        y_pred = self(batch)  # tensor of shape [n_samples, n_phenotypes]
        y_true = batch["phenotypes"]  # tensor of shape [n_samples, n_phenotypes]
        phenotype_mask = batch[
            "phenotype_mask"
        ]  # tensor of shape [n_samples, n_phenotypes]

        self.validation_step_outputs.append(
            {
                "y_pred": y_pred,
                "b_pred": b_pred,
                "y_true": y_true,
                "phenotype_mask": phenotype_mask,
            }
        )

    def on_validation_epoch_end(self):
        """
        Evaluate accumulated phenotype predictions at the end of the validation epoch,
        adapted for stacked y_pred [n_samples, n_phenotypes] and vmap-based metrics.
        """
        all_y_pred = torch.cat(
            [batch["y_pred"] for batch in self.validation_step_outputs], dim=0
        )  # Concatenate along sample dimension
        all_y_true = torch.cat(
            [batch["y_true"] for batch in self.validation_step_outputs], dim=0
        )
        all_phenotype_mask = torch.cat(
            [batch["phenotype_mask"] for batch in self.validation_step_outputs], dim=0
        )

        all_b_pred = torch.cat(
            [batch["b_pred"] for batch in self.validation_step_outputs], dim=0
        )  # Concatenate along sample dimension
        self.validation_step_outputs.clear()

        results = dict()
        for name, fn in self.metric_fns.items():
            # Define vmap-compatible metric function (same as in training_step)
            def metric_fn_single_phenotype_column(
                preds_pheno_col, true_pheno_col, mask_pheno_col
            ):
                masked_true_pheno = torch.nan_to_num(true_pheno_col, nan=0.0)
                masked_preds_pheno = preds_pheno_col * mask_pheno_col

                if masked_true_pheno.numel() > 0:
                    unreduced_loss = fn(
                        masked_preds_pheno, masked_true_pheno
                    )  # Apply mask to fn inputs
                    return unreduced_loss.sum() / mask_pheno_col.sum()
                else:
                    return torch.tensor(np.inf, device=true_pheno_col.device)

            vectorized_metric_fn = torch.vmap(
                metric_fn_single_phenotype_column, in_dims=(1, 1, 1), out_dims=0
            )
            metric_values = vectorized_metric_fn(
                all_y_pred, all_y_true, all_phenotype_mask
            )  # Shape (n_phenos,)

            results[name] = torch.mean(metric_values)
            self.log(f"val_{name}", results[name])

        all_corrs = []
        for i, p in enumerate(self.phenotypes):
            this_b = all_b_pred[:, self.training_regions_mask[i]][
                all_phenotype_mask[:, i]
            ]
            this_y = all_y_true[:, i][all_phenotype_mask[:, i]]
            stacked_tensors = torch.cat([this_b, this_y.unsqueeze(1)], dim=1)
            full_corr_matrix = torch.corrcoef(stacked_tensors.T)
            corrs = torch.abs(full_corr_matrix[:-1, -1])
            all_corrs.append(corrs)
        all_corrs = torch.cat(all_corrs)

        name = "avg_correlation"
        results[name] = all_corrs.mean(dim=0)
        self.log(f"val_{name}", results[name])
        loss = results[self.hparams.metrics["loss"]]
        if torch.isnan(loss):
            logger.debug("NaNs found in validation loss")

        self.best_objective = self.objective_operation(
            self.best_objective, results[self.hparams.metrics["objective"]].item()
        )
        ## for some reason this doesn't work as expected
        ## best_objective is not logged to wandb
        # if self.best_objective != previous_best:
        #     for name, value in results.items():
        #         self.log(f"best_{name}", value)
        #     self.log("best_epoch", self.current_epoch)
        #     logger.info(f"New best objective: {self.best_objective}")

    def test_step(self, batch: dict, batch_idx: int):
        """
        During testing, we do not compute backward passes, such that we can accumulate
        phenotype predictions and evaluate them afterward as a whole.

        :param batch: A dictionary containing the testing batch data.
        :type batch: dict
        :param batch_idx: The index of the current testing batch.
        :type batch_idx: int

        :returns: dict: A dictionary containing phenotype predictions ("y_pred")
            and corresponding ground truth values ("y").
        :rtype: dict
        """
        return {"y_pred": self(batch), "y": batch["y"]}

    def test_epoch_end(self, prediction_y: List[Dict[str, torch.Tensor]]):
        """
        Evaluate accumulated phenotype predictions at the end of the testing epoch.

        :param prediction_y: A list of dictionaries containing accumulated phenotype predictions
            and corresponding ground truth values obtained during the testing process.
        :type prediction_y: List[Dict[str, Dict[str, torch.Tensor]]]
        """
        y_pred = torch.cat([p["y_pred"] for p in prediction_y])
        y = torch.cat([p["y"] for p in prediction_y])

        results = {}
        for name, fn in self.metric_fns.items():
            results[name] = fn(y_pred, y)
            self.log(f"val_{name}", results[name])

        self.best_objective = self.objective_operation(
            self.best_objective, results[self.hparams.metrics["objective"]].item()
        )

    def configure_callbacks(self):
        return [ModelSummary()]


class DeepSetAgg(lt.LightningModule):
    """
    class contains the gene impairment module used for burden computation.

    Variants are fed through an embedding network Phi to compute a variant embedding.
    The variant embedding is processed by a permutation-invariant aggregation to yield a gene embedding.
    Afterward, the second network Rho estimates the final gene impairment score.
    All parameters of the gene impairment module are shared across genes and traits.
    """

    def __init__(
        self,
        n_annotations: int,
        phi_layers: int,
        phi_hidden_dim: int,
        rho_layers: int,
        rho_hidden_dim: int,
        activation: str,
        pool: str,
        output_dim: int = 1,
        dropout: Optional[float] = None,
        use_sigmoid: bool = False,
        reverse: bool = False,
        use_skip_connection: bool = False,
        use_batchnorm: Union[bool, dict] = False,
    ):
        """
        Initializes the DeepSetAgg module.

        :param n_annotations: Number of annotations.
        :type n_annotations: int
        :param phi_layers: Number of layers in Phi.
        :type phi_layers: int
        :param phi_hidden_dim: Internal dimensionality of linear layers in Phi.
        :type phi_hidden_dim: int
        :param rho_layers: Number of layers in Rho.
        :type rho_layers: int
        :param rho_hidden_dim: Internal dimensionality of linear layers in Rho.
        :type rho_hidden_dim: int
        :param activation: Activation function used; should match its name in torch.nn.
        :type activation: str
        :param pool: Invariant aggregation function used to aggregate gene variants. Possible values: 'max', 'sum'.
        :type pool: str
        :param output_dim: Number of burden scores. Defaults to 1. (optional)
        :type output_dim: int
        :param dropout: Probability by which some parameters are set to 0. (optional)
        :type dropout: Optional[float]
        :param use_sigmoid: Whether to project burden scores to [0, 1]. Also used as a linear activation function during training. Defaults to False. (optional)
        :type use_sigmoid: bool
        :param reverse: Whether to reverse the burden score (used during association testing). Defaults to False. (optional)
        :type reverse: bool
        """
        super().__init__()
        logger.info(f"use skip connection: {use_skip_connection}")
        self.output_dim = output_dim
        self.activation = getattr(nn, activation)()
        if dropout is not None:
            self.dropout = nn.Dropout(p=dropout)
        self.use_sigmoid = use_sigmoid
        self.reverse = reverse
        self.use_skip_connection = use_skip_connection
        # if isinstance(use_batchnorm, dict):
        #     # todo change this! the type of use_batchnorm shouldn't be variable (dict or bool)
        #     affine = use_batchnorm.get("affine", True)
        #     use_batchnorm = True
        # else:
        use_batchnorm = bool(use_batchnorm)
        # affine = True
        # setup of Phi
        phi_input_dim = n_annotations

        self.phi_layers = nn.ModuleList()
        for i in range(phi_layers):
            layer = nn.ModuleDict(
                {
                    "linear": nn.Linear(phi_input_dim, phi_hidden_dim),
                    "activation": self.activation,
                }
            )
            if use_batchnorm:
                layer["batchnorm"] = nn.BatchNorm1d(phi_hidden_dim)  # , affine=affine)
            if dropout is not None:
                if dropout > 0:
                    layer["dropout"] = nn.Dropout(p=dropout)
            self.phi_layers.append(layer)
            phi_input_dim = phi_hidden_dim  # update for next layer

        # setup permutation-invariant aggregation function
        if pool not in ("sum", "max"):
            raise ValueError(f"Unknown pooling operation {pool}")
        self.pool = pool

        # setup of Rho
        rho_input_dim = phi_hidden_dim
        self.rho_layers = nn.ModuleList()
        for i in range(rho_layers - 1):
            layer = nn.ModuleDict(
                {
                    "linear": nn.Linear(rho_input_dim, rho_hidden_dim),
                    "activation": self.activation,
                }
            )
            # if use_batchnorm:
            #     layer["batchnorm"] = nn.BatchNorm1d(rho_hidden_dim)
            if dropout is not None:
                layer["dropout"] = nn.Dropout(p=dropout)
            self.rho_layers.append(layer)
            rho_input_dim = rho_hidden_dim

        # Final Rho output layer
        self.rho_output = nn.Linear(rho_input_dim, self.output_dim)

    def set_reverse(self, reverse: bool = True):
        """
        Reverse burden score during association testing if the model predicts in negative space.

        :param reverse: Indicates whether the 'reverse' attribute should be set to True or False.
            Defaults to True.
        :type reverse: bool

        Note:
        Compare associate.py, reverse_models() for further detail
        """
        self.reverse = reverse

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        # genotypes: torch.Tensor,
        # annotations: torch.Tensor,
        # variant_gene_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Perform a forward pass through the model.

        :param x: Batched input data
        :type x: tensor

        :returns: Burden scores
        :rtype: tensor
        """
        # x = self.phi(batch["annotations"])  # variants x phi_latent
        x_phi = batch["annotations"]
        for i, layer in enumerate(self.phi_layers):
            residual = x_phi
            x_phi = layer["linear"](x_phi)
            if "batchnorm" in layer:
                x_phi = layer["batchnorm"](x_phi)
            if "dropout" in layer:
                x_phi = layer["dropout"](x_phi)
            x_phi = layer["activation"](x_phi)
            if (x_phi.shape == residual.shape) and self.use_skip_connection:
                x_phi = x_phi + residual
        x = x_phi  # variants x phi_latent

        # TODO: test both cases for correctness
        if self.pool == "sum":
            if batch["variant_gene_mask"] is None:
                x = torch.matmul(
                    batch["genotypes"].T, x
                )  # samples x variants x phi_latent
                x = x.reshape(
                    (x.shape[0], 1, x.shape[1])
                )  # samples x genes x phi_latent
            else:
                x = torch.einsum(
                    "ij,jk->ijk", batch["genotypes"].T, x
                )  # samples x variants x phi_latent
                # x = torch.einsum(
                #     "ijk,jl->ilk", x, batch["variant_gene_mask"]
                # )  # samples x genes x phi_latent
                x = torch.cat(
                    [
                        torch.sum(z, dim=1, keepdim=True)
                        for z in torch.split(x, batch["region_widths"], dim=1)
                    ],
                    dim=1,
                )
        else:
            raise NotImplementedError  # TODO: Implement!
            # TODO: Maybe make this mask within dataloader
            max_mask = (
                torch.where(batch["genotypes"], 0, float("-inf"))
                .type(x.type())
                .to(x.device)
                .requires_grad_(False)
            )
            # Multiply variant embeddings with genotypes along variant dim
            # Add max_mask - will use broadcasting along embedding (last) dim
            x = torch.max(
                torch.einsum("ijl,lk->ijkl", batch["genotypes"], x) + max_mask, dim=1
            ).values

        for layer in self.rho_layers:
            residual = x
            x = layer["linear"](x)
            # if "batchnorm" in layer:
            #     x = layer["batchnorm"](x)
            if "dropout" in layer:
                x = layer["dropout"](x)
            x = layer["activation"](x)
            if (x.shape == residual.shape) and self.use_skip_connection:
                x = x + residual

        x = self.rho_output(x).squeeze(dim=2)
        # x = self.rho(x).squeeze(dim=2)  # samples x genes

        if self.reverse:
            x = -x
        if self.use_sigmoid:
            x = torch.sigmoid(x)

        return x


# def forward_single_gene_reference(
#     self,
#     genotypes: torch.Tensor,  # samples x variants
#     annotations: torch.Tensor,  # variants x annotations
# ) -> torch.Tensor:
#     """
#     Perform a forward pass through the model - reference implementation,
#     works for a single gene only.

#     :param x: Batched input data
#     :type x: tensor

#     :returns: Burden scores
#     :rtype: tensor
#     """
#     variant_embeddings = [
#         self.phi(annotations[i]).squeeze() for i in range(annotations.shape[0])
#     ]

#     gene_embeddings = torch.zeros(genotypes.shape[0], variant_embeddings[0].shape[0])
#     for i in range(genotypes.shape[0]):
#         for j in range(genotypes.shape[1]):
#             gene_embeddings[i] += genotypes[i][j] * variant_embeddings[j]

#     x = self.rho(gene_embeddings).squeeze()  # shape (samples, )

#     if self.reverse:
#         x = -x
#     if self.use_sigmoid:
#         x = torch.sigmoid(x)

#     return x


class DeepSet(BaseModel):
    """
    Wrapper class for burden computation, that also does phenotype prediction.
    It inherits parameters from BaseModel, which is where Pytorch Lightning specific functions
    like "training_step" or "validation_epoch_end" can be found.
    Those functions are called in background by default.
    """

    def __init__(
        self,
        config: dict,
        n_annotations: int,
        n_genes: Dict[str, int],
        # n_phenotypes: int,
        # gene_covariatephenotype_mask: Optional[torch.Tensor] = None,
        # training_regions: Optional[Dict[str, np.ndarray]],
        # regions: List,#newly added
        agg_model: Optional[nn.Module] = None,
        # use_sigmoid: bool = False,
        reverse: bool = False,
        n_covariates: int = 0,
        **kwargs,
    ):
        """
        Initialize the DeepSet model.

        :param config: Containing the content of config.yaml.
        :type config: dict
        :param n_annotations: Contains the number of annotations used for each phenotype.
        :type n_annotations: Dict[str, int]
        :param n_covariates: Contains the number of covariates used for each phenotype.
        :type n_covariates: Dict[str, int]
        :param n_genes: Contains the number of genes used for each phenotype.
        :type n_genes: Dict[str, int]
        :param phenotypes: Contains the phenotypes used during training.
        :type phenotypes: List[str]
        :param agg_model: Model used for burden computation. If not provided, it will be initialized. (optional)
        :type agg_model: Optional[lt.LightningModule / nn.Module]
        :param use_sigmoid: Determines if burden scores should be projected to [0, 1]. Acts as a linear activation
            function to mimic association testing during training.
        :type use_sigmoid: bool
        :param reverse: Determines if the burden score should be reversed (used during association testing).
        :type reverse: bool
        :param kwargs: Additional keyword arguments.
        """
        super().__init__(
            config,
            n_annotations,
            n_covariates,
            n_genes,
            # training_regions,  # n_phenotypes,
            # regions,
            **kwargs,
        )

        logger.info("Initializing DeepSet model with parameters:")
        pprint(self.hparams)
        # if n_covariates > 0:
        #     raise NotImplementedError(
        #         "Covariate handling is currently not implemented. Regress out all covariates"
        #     )
        activation = get_hparam(self, "activation", "LeakyReLU")
        pool = get_hparam(self, "pool", "sum")
        dropout = get_hparam(self, "dropout", None)
        use_sigmoid = get_hparam(self, "use_sigmoid", False)
        use_skip_connection = get_hparam(self, "use_skip_connection", False)
        use_batchnorm = get_hparam(self, "use_batchnorm", False)
        logger.info(f"Using skip connection: {use_skip_connection}")

        # self.agg_model compresses a batch
        # from: samples x genes x annotations x variants
        # to: samples x genes
        if agg_model is not None:
            self.agg_model = agg_model
        else:
            self.agg_model = DeepSetAgg(
                self.hparams.n_annotations,
                self.hparams.phi_layers,
                self.hparams.phi_hidden_dim,
                self.hparams.rho_layers,
                self.hparams.rho_hidden_dim,
                activation,
                pool,
                dropout=dropout,
                use_sigmoid=use_sigmoid,
                use_skip_connection=use_skip_connection,
                use_batchnorm=use_batchnorm,
                reverse=reverse,
            )
        self.agg_model.train(True if self.hparams.stage == "train" else False)
        # afterwards genes are concatenated with covariates
        # to: samples x (genes + covariates)

        self.gene_pheno = nn.ModuleDict(
            {
                pheno: nn.Linear(self.hparams.n_genes[pheno], 1)
                for pheno in self.hparams.n_genes.keys()
            }
        )

    # TODO should we just make this part of the init function?
    def set_training_regions(
        self,
        regions,
        training_regions,
        betas: dict = None,
        fix_betas: bool = False,
        freeze_betas_for_epochs: int = float("inf"),
    ):
        # set training regions:
        if training_regions is not None:
            self.phenotypes = list(training_regions.keys())

            self.training_regions_mask = [
                np.isin(regions, this_training_regions)
                for this_training_regions in training_regions.values()
            ]
            self._betas_currently_frozen = False
            if betas is not None:
                with torch.no_grad():
                    for pheno, linear in self.gene_pheno.items():
                        linear.weight.data.copy_(
                            torch.from_numpy(betas[pheno]).float().unsqueeze(0)
                        )
                        linear.bias.fill_(0.0)
                if fix_betas:
                    for linear in self.gene_pheno.values():
                        for param in linear.parameters():
                            param.requires_grad = False
                        self._betas_currently_frozen = True
                    self.freeze_betas_for_epochs = freeze_betas_for_epochs
                    logger.info(
                        f"Freezing betas for {self.freeze_betas_for_epochs} epochs"
                    )

    def forward(self, batch) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through the model.

        :param batch: Dictionary of phenotypes, each containing the following keys:
            - indices (tensor): Indices for the underlying dataframe.
            - covariates (tensor): Covariates of samples, e.g., age. Content: samples x covariates.
            - rare_variant_annotations (tensor): Annotated genomic variants. Content: samples x genes x annotations x variants.
            - y (tensor): Actual phenotypes (ground truth data).
        :type batch: dict

        :returns: Dictionary containing predicted phenotypes
        :rtype: dict
        """

        x = self.agg_model(
            batch
            # batch["genotypes"],  # samples x variants
            # batch["annotations"],  # samples x genes
            # batch["variant_gene_mask"],  # variants x genes
        )  # samples x genes

        # TODO! Subset seed genes rather than splitting into multiple tensors
        if not self.hparams.agg_only:
            # x_regions = torch.split(x, self.training_region_splits, dim=1)
            result = [
                self.gene_pheno[self.phenotypes[i]](
                    torch.cat(
                        (
                            # batch["covariates"],  # [batch["phenotype_mask"][:,i]],
                            x[
                                :, self.training_regions_mask[i]
                            ],  # [batch["phenotype_mask"][:,i]]))
                        ),
                        dim=1,
                    )
                )
                for i in range(len(self.phenotypes))
            ]
            result = torch.stack(result, dim=1).squeeze()
        else:
            result = x

        return result

    # def forward_reference(
    #     self, batch, training_regions: Dict[str, np.ndarray]
    # ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    #     """
    #     Forward pass through the model - reference implementation.

    #     :param batch: Dictionary of phenotypes, each containing the following keys:
    #         - indices (tensor): Indices for the underlying dataframe.
    #         - covariates (tensor): Covariates of samples, e.g., age. Content: samples x covariates.
    #         - rare_variant_annotations (tensor): Annotated genomic variants. Content: samples x genes x annotations x variants.
    #         - y (tensor): Actual phenotypes (ground truth data).
    #     :type batch: dict

    #     :returns: Dictionary containing predicted phenotypes
    #     :rtype: dict
    #     """
    #     assert batch["regions"] == np.concatenate(list(training_regions.values()))
    #     assert len(batch["regions"]) == len(batch["region_widths"])
    #     assert len(batch["region_widths"]) == len(training_regions)
    #     assert [
    #         x == len(y)f
    #         for x, y in zip(batch["region_widths"], training_regions.values())
    #     ]

    #     genotypes_by_gene = torch.split(
    #         batch["genotypes"], batch["region_widths"], dim=0
    #     )
    #     annotations_by_gene = torch.split(
    #         batch["annotations"], batch["region_widths"], dim=0
    #     )
    #     gene_scores = torch.cat(
    #         [
    #             self.agg_model.forward_single_gene_reference(g, a)
    #             for g, a in zip(genotypes_by_gene, annotations_by_gene)
    #         ]
    #     )

    #     if not self.hparams.agg_only:
    #         # TODO: Split gene_scores, compute for each phenotype

    #         x_regions = torch.split(x, self.training_region_splits, dim=1)
    #         result = torch.cat(
    #             [
    #                 self.gene_pheno[self.phenotypes[i]](
    #                     torch.cat((batch["covariates"], x_regions[i]), dim=1)
    #                 )
    #                 for i in range(len(self.phenotypes))
    #             ],
    #             dim=1,
    #         )
    #     else:
    #         result = x

    #     return result

    def on_train_epoch_start(self):
        # Unfreeze when we reach the target epoch
        if (
            self._betas_currently_frozen
            and self.current_epoch >= self.freeze_betas_for_epochs
        ):
            logger.info("unfreezing betas")
            for p in self.gene_pheno.parameters():
                p.requires_grad = True
            self._betas_currently_frozen = False


class LinearAgg(lt.LightningModule):
    """
    To capture only linear effect, this model can be used as it only uses a single
    linear layer without a non-linear activation function.
    It still contains the gene impairment module used for burden computation.
    """

    def __init__(
        self, n_annotations: int, pool: str, output_dim: int = 1, reverse: bool = False
    ):
        """
        Initialize the LinearAgg model.

        :param n_annotations: Number of annotations.
        :type n_annotations: int
        :param pool: Pooling method ("sum" or "max") to be used.
        :type pool: str
        :param output_dim: Dimensionality of the output. Defaults to 1. (optional)
        :type output_dim: int
        """
        super().__init__()

        self.output_dim = output_dim
        self.pool = pool

        self.linear = nn.Linear(n_annotations, self.output_dim)
        self.reverse = reverse

    def set_reverse(self, reverse: bool = True):
        """
        Reverse burden score during association testing if the model predicts in negative space.

        :param reverse: Indicates whether the 'reverse' attribute should be set to True or False.
            Defaults to True.
        :type reverse: bool

        Note:
        Compare associate.py, reverse_models() for further detail
        """
        self.reverse = reverse

    def forward(self, x):
        """
        Perform a forward pass through the model.

        :param x: Batched input data
        :type x: tensor

        :returns: Burden scores
        :rtype: tensor
        """
        x = self.linear(
            x.permute((0, 1, 3, 2))
        )  # x.shape = samples x genes x variants x output_dim
        if self.pool == "sum":
            x = torch.sum(x, dim=2)
        else:
            x = torch.max(x, dim=2).values
        # Now x.shape = samples x genes x output_dim
        if self.reverse:
            x = -x
        return x


class TwoLayer(BaseModel):
    """
    Wrapper class to capture linear effects. Inherits parameters from BaseModel,
    which is where Pytorch Lightning specific functions like "training_step" or
    "validation_epoch_end" can be found. Those functions are called in background by default.
    """

    def __init__(
        self,
        config: dict,
        n_annotations: int,
        n_covariates: int,
        n_genes: int,
        agg_model: Optional[nn.Module] = None,
        **kwargs,
    ):
        """
        Initializes the TwoLayer model.

        :param config: Represents the content of config.yaml.
        :type config: dict
        :param n_annotations: Number of annotations.
        :type n_annotations: int
        :param n_covariates: Number of covariates.
        :type n_covariates: int
        :param n_genes: Number of genes.
        :type n_genes: int
        :param agg_model: Model used for burden computation. If not provided, it will be initialized. (optional)
        :type agg_model: Optional[nn.Module]
        :param kwargs: Additional keyword arguments.
        """
        super().__init__(config, n_annotations, n_covariates, n_genes, **kwargs)

        logger.info("Initializing TwoLayer model with parameters:")
        pprint(self.hparams)

        n_annotations = self.hparams.n_annotations
        pool = get_hparam(self, "pool", "sum")

        if agg_model is not None:
            self.agg_model = agg_model
        else:
            self.agg_model = LinearAgg(n_annotations, pool)

        if self.hparams.stage == "val":
            self.agg_model.eval()
            for param in self.agg_model.parameters():
                param.requires_grad = False
        else:
            self.agg_model.train()
            for param in self.agg_model.parameters():
                param.requires_grad = True

        self.gene_pheno = nn.ModuleDict(
            {
                pheno: nn.Linear(
                    self.hparams.n_covariates + self.hparams.n_genes[pheno], 1
                )
                for pheno in self.hparams.phenotypes
            }
        )

    def forward(self, batch):
        """
        Forward pass through the model.

        :param batch: Dictionary of phenotypes, each containing the following keys:
            - indices (tensor): Indices for the underlying dataframe.
            - covariates (tensor): Covariates of samples, e.g., age. Content: samples x covariates.
            - rare_variant_annotations (tensor): Annotated genomic variants. Content: samples x genes x annotations x variants.
            - y (tensor): Actual phenotypes (ground truth data).
        :type batch: dict

        :returns: Dictionary containing predicted phenotypes
        :rtype: dict
        """
        result = dict()
        for pheno, this_batch in batch.items():
            x = this_batch["rare_variant_annotations"]
            # x.shape = samples x genes x annotations x variants
            x = self.agg_model(x).squeeze(dim=2)
            # x.shape = samples x genes
            x = torch.cat((this_batch["covariates"], x), dim=1)
            # x.shape = samples x (genes + covariates)
            result[pheno] = self.gene_pheno[pheno](x).squeeze(dim=1)
            # result[pheno].shape = samples
        return result
