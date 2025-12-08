import logging
import sys
from pprint import pprint
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import pytorch_lightning as lt
from pytorch_lightning.callbacks import ModelSummary

# --- Logging Setup (Retained) ---
logging.basicConfig(
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# --- Metrics Dictionary (Retained) ---
METRICS = {
    "MAE": nn.L1Loss,
    "MSE": nn.MSELoss,
}


# --- Helper Function (Retained) ---
def get_hparam(module: lt.LightningModule, param: str, default: Any):
    if hasattr(module.hparams, param):
        return getattr(module.hparams, param)
    else:
        return default


# --- DeepSetAgg Class (Retained) ---
class DeepSetAgg(lt.LightningModule):
    """
    Class containing the gene impairmenDt module (Psi) used for burden computation.

    Variants (annotations) are embedded (Phi), aggregated (Pool), and scored (Rho).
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
        use_skip_connection: bool = False,
        use_batchnorm: Union[bool, dict] = False,
    ):
        """
        Initializes the DeepSetAgg module.
        """
        super().__init__()
        logger.info(f"use skip connection: {use_skip_connection}")
        self.output_dim = output_dim
        self.activation = getattr(nn, activation)()
        if dropout is not None:
            self.dropout = nn.Dropout(p=dropout)
        self.use_skip_connection = use_skip_connection
        use_batchnorm = bool(use_batchnorm)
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
                layer["batchnorm"] = nn.BatchNorm1d(phi_hidden_dim)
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
            if dropout is not None:
                layer["dropout"] = nn.Dropout(p=dropout)
            self.rho_layers.append(layer)
            rho_input_dim = rho_hidden_dim

        # Final Rho output layer
        self.rho_output = nn.Linear(rho_input_dim, self.output_dim)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Perform a forward pass through the model.
        """
        x_phi = batch[
            "annotations"
        ]  # all_unique_variants (x2 for homoz) x n_annotations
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
        x = x_phi  # all_unique_variants (x2 for homoz) x d

        region_splits = torch.split(x, batch["region_widths"], dim=0)
        gene_scores = []
        for i, region in enumerate(region_splits):
            sample_splits = torch.split(region, batch["nested_sample_splits"][i], dim=0)
            if self.pool == "sum":
                gene_embed = torch.stack(
                    [torch.sum(split, dim=0, keepdim=True) for split in sample_splits]
                )
                # samples_g x phi_latent

            # check batch norm
            for layer in self.rho_layers:
                residual = gene_embed
                gene_embed = layer["linear"](gene_embed)
                if "dropout" in layer:
                    gene_embed = layer["dropout"](gene_embed)
                gene_embed = layer["activation"](gene_embed)
                if (gene_embed.shape == residual.shape) and self.use_skip_connection:
                    gene_embed = gene_embed + residual

            x = self.rho_output(gene_embed).squeeze()  # samples_g x 1
            gene_scores.append(x)
        return gene_scores  # List of [samples_g x 1] per gene (length G_total)


def get_full_score_matrix(batch, gene_scores_list):
    region_sample_masks = batch["region_sample_masks"]
    G_total = len(gene_scores_list)
    device = gene_scores_list[0].device
    S = batch["phenotypes"].shape[0]
    all_scores = torch.zeros(S, G_total, device=device, dtype=gene_scores_list[0].dtype)
    for i in range(G_total):
        all_scores[region_sample_masks[i], i] = gene_scores_list[i]
    return all_scores


# --- DeeprSet Class (Integrated) ---
class DeepSet(lt.LightningModule):
    """
    Integrates BaseModel's utility with DeepSet's architecture and training logic.
    """

    def __init__(
        self,
        config: dict,
        n_annotations: int,
        n_genes: int,
        # BaseModel params
        agg_only: bool = False,
        stage: str = "train",
        # DeepSet params
        agg_model: Optional[nn.Module] = None,
        lambda_plof: float = 0,
        fix_betas: bool = False,
        **kwargs,
    ):
        """
        Initialize the DeepRvat model (BaseModel logic integrated).
        """
        super().__init__()

        # --- BaseModel INIT: Hyperparameter Saving & Metric Setup ---
        self.save_hyperparameters(config)
        self.save_hyperparameters(kwargs)
        self.save_hyperparameters(
            "n_annotations", "n_genes", "agg_only", "stage", "lambda_plof"
        )

        self.metric_fns = {
            name: METRICS[name](reduction="none")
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

        # Retrieve DeepSet specific parameters
        self.lambda_plof = lambda_plof

        logger.info("Initializing DeepSet model with parameters:")
        pprint(self.hparams)

        activation = get_hparam(self, "activation", "LeakyReLU")
        pool = get_hparam(self, "pool", "sum")
        dropout = get_hparam(self, "dropout", None)
        use_skip_connection = get_hparam(self, "use_skip_connection", False)
        use_batchnorm = get_hparam(self, "use_batchnorm", False)
        logger.info(f"Using skip connection: {use_skip_connection}")

        # 1. Initialize Aggregation Model (Psi) - Using DeepSetAgg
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
                use_skip_connection=use_skip_connection,
                use_batchnorm=use_batchnorm,
            )
        self.agg_model.train(True if self.hparams.stage == "train" else False)

        # Determine total number of genes (G_total)
        total_genes = self.hparams.n_genes
        # 2. Single-Gene Prediction Parameters (Beta_j^(p) and Bias)
        if fix_betas:
            self.gene_weights_beta = nn.Parameter(
                torch.ones(total_genes), requires_grad=False
            )
            self.bias_single_gene = nn.Parameter(
                torch.zeros(total_genes), requires_grad=False
            )
        else:
            self.gene_weights_beta = nn.Parameter(torch.randn(total_genes) * 0.01)
            self.bias_single_gene = nn.Parameter(torch.zeros(total_genes))
        # Ensure parameters are on the correct device if already set
        if hasattr(self, "device"):
            self.gene_weights_beta.data = self.gene_weights_beta.data.to(self.device)
            self.bias_single_gene.data = self.bias_single_gene.data.to(self.device)

    # --- BaseModel METHODS (Integrated) ---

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

    def validation_step(self, batch: dict, batch_idx: int):
        """
        Validation step adapted for stacked y_pred [n_samples, n_phenotypes].
        """
        # Call the DeepSetAgg model's forward pass
        gene_scores_list = self.agg_model(batch)
        all_scores = get_full_score_matrix(batch, gene_scores_list)

        y_true = batch["phenotypes"]
        phenotype_mask = batch["phenotype_mask"]

        self.validation_step_outputs.append(
            {
                "gene_scores": all_scores,
                "y_true": y_true,
                "phenotype_mask": phenotype_mask,
            }
        )

    def on_validation_epoch_end(self):
        """
        Evaluate accumulated phenotype predictions at the end of the validation epoch.
        """
        all_y_true = torch.cat(
            [batch["y_true"] for batch in self.validation_step_outputs], dim=0
        )
        all_phenotype_mask = torch.cat(
            [batch["phenotype_mask"] for batch in self.validation_step_outputs], dim=0
        )

        all_scores = torch.cat(
            [batch["gene_scores"] for batch in self.validation_step_outputs], dim=0
        )
        self.validation_step_outputs.clear()

        results = dict()
        results["MSE"] = torch.tensor(1, device=self.device)  # TODO fix

        corrs = []
        for i in range(all_y_true.shape[1]):  # for each gene
            phenotype_mask = all_phenotype_mask[:, i]

            y_true = all_y_true[:, i][phenotype_mask]
            y_pred = all_scores[:, i][phenotype_mask]

            if y_true.numel() < 2:
                corrs.append(torch.tensor(float("nan"), device=y_true.device))
                continue
            mat = torch.stack([y_true, y_pred], dim=0)
            corr = torch.corrcoef(mat)[0, 1]
            corrs.append(corr)

        abs_corrs = torch.abs(torch.stack(corrs))  # [G]
        name = "avg_abs_correlation"
        results[name] = abs_corrs.mean(dim=0)
        self.log(f"val_{name}", results[name])

        # loss = results[self.hparams.metrics["loss"]]
        # if torch.isnan(loss):
        #     logger.debug("NaNs found in validation loss")

        self.best_objective = self.objective_operation(
            self.best_objective, results[self.hparams.metrics["objective"]].item()
        )

    def configure_callbacks(self):
        return [ModelSummary()]

    # --- DeepSet-Specific METHODS (Integrated and Overridden) ---

    def forward(self, batch) -> torch.Tensor:
        """
        Forward pass: Computes and returns the Gene Impairment Scores (Psi(V_ij)) for all genes.
        """
        # x is Psi(V_ij), shape: samples x total_genes
        x = self.agg_model(batch)
        return x

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """
        Calculates the Single-Gene Training Objective (L_Single, Total) including
        MSE and Biologically Informed Regularization terms.
        """

        gene_scores_list = self.agg_model(batch)

        all_scores = get_full_score_matrix(batch, gene_scores_list)

        phenotype_mask = batch["phenotype_mask"]
        y_true = batch["phenotypes"]

        y_hat = all_scores * self.gene_weights_beta + self.bias_single_gene
        # y_hat = all_scores

        squared_error = (y_true - y_hat) ** 2  # [S, G]
        masked_squared_error = squared_error * phenotype_mask  # [S, G]

        total_valid_predictions = phenotype_mask.sum()
        L_single_mse = masked_squared_error.sum() / total_valid_predictions.clamp(min=1)

        # # B. Single PLOF Constraint (L_PLOF)
        # L_plof = torch.tensor(0.0, device=device)
        # if self.lambda_plof > 0:
        #     # Indicator I(PLOF allele count = 1) -> [S, G_total]
        #     single_plof_ind = batch["single_plof_ind"].to(device) # genes x samples
        #     if torch.sum(single_plof_ind) != 0:
        #         L_plof_terms = torch.abs(all_scores[single_plof_ind] - 1)
        #         L_plof = torch.sum(L_plof_terms) / torch.sum(single_plof_ind).clamp(min=1)
        #         L_plof = self.lambda_plof * L_plof

        # 4. Total Loss (L_Single, Total)
        loss = L_single_mse

        # 5. Logging
        self.log(
            "train_L_Single_MSE",
            L_single_mse,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        # self.log("train_L_plof_reg", L_plof, on_step=True, on_epoch=True)
        self.log(
            f"train_{self.hparams.metrics['loss']}", loss, on_step=True, on_epoch=True
        )

        if torch.isnan(loss):
            logger.debug("NaNs found in training loss")
            raise RuntimeError("NaNs found in training loss")

        return loss
