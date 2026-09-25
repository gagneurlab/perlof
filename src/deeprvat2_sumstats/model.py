import logging
import sys
from pprint import pprint
from typing import Any, Optional, Union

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


def _rank(x: torch.Tensor) -> torch.Tensor:
    """1-based ranks with ties averaged (scipy's `rankdata(method="average")`).

    Ties matter here: variants with identical annotations get identical scores.
    """
    sorted_x, order = torch.sort(x)
    _, inverse, counts = torch.unique_consecutive(
        sorted_x, return_inverse=True, return_counts=True
    )
    ends = counts.cumsum(0)
    avg_rank = (ends - counts + ends + 1).to(x.dtype) / 2  # mean of start+1 .. end
    ranks = torch.empty_like(x)
    ranks[order] = avg_rank[inverse]
    return ranks


def _spearman(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # float32: under bf16-mixed the scores arrive as bf16, which holds integers
    # exactly only up to 256 and would round the ranks of larger genes
    a, b = a.float(), b.float()
    return torch.corrcoef(torch.stack([_rank(a), _rank(b)]))[0, 1]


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
                layer["batchnorm"] = nn.LayerNorm(phi_hidden_dim)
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
        print("rho_layers:", rho_layers)
        for i in range(rho_layers - 1):
            print("Adding rho layer", i)
            layer = nn.ModuleDict(
                {
                    "linear": nn.Linear(rho_input_dim, rho_hidden_dim),
                    "activation": self.activation,
                }
            )
            if use_batchnorm:
                layer["batchnorm"] = nn.LayerNorm(rho_hidden_dim)
            if dropout is not None:
                layer["dropout"] = nn.Dropout(p=dropout)
            self.rho_layers.append(layer)
            rho_input_dim = rho_hidden_dim

        # Final Rho output layer
        self.rho_output = nn.Linear(rho_input_dim, self.output_dim)

    def forward(self, batch) -> torch.Tensor:
        """
        Fully vectorized forward:
        - φ: per-variant MLP
        - pooling: sum over variants per (sample, gene)
        - ρ: per-gene MLP in batch
        Returns:
            gene_scores: [S, G] tensor (S = #samples, G = #genes)
        """

        # ----------------------
        # 1) φ-network on all variants at once
        # ----------------------
        x_phi = batch["annotations"]  # [V, d_in], V = #variants
        device = x_phi.device

        for layer in self.phi_layers:
            residual = x_phi
            x_phi = layer["linear"](x_phi)
            if "batchnorm" in layer:
                x_phi = layer["batchnorm"](x_phi)
            if "dropout" in layer:
                x_phi = layer["dropout"](x_phi)
            x_phi = layer["activation"](x_phi)
            if self.use_skip_connection and (x_phi.shape == residual.shape):
                x_phi = x_phi + residual

        x = x_phi  # [V, d_phi]

        # ----------------------
        # 2) Pool variants → (sample, gene) embeddings (sum)
        # ----------------------
        # Required: global indices for each variant
        #   variant_sample_idx: [V] in [0, S-1]
        #   variant_gene_idx:   [V] in [0, G-1]
        variant_sample_idx = batch["variant_sample_idx"].to(device).long()  # [V]
        variant_gene_idx = batch["variant_gene_idx"].to(device).long()  # [V]

        # Infer dimensions
        if "phenotypes" in batch.keys():
            S = batch["phenotypes"].shape[0]  # number of samples
            G = batch["phenotypes"].shape[1]  # number of genes  (or self.n_genes)
        else:
            S = batch["n_samples"]
            G = batch["n_genes"]
        V, d_phi = x.shape

        # Flatten (sample, gene) into a single index: flat = sample * G + gene
        # only for observed pairs
        flat_idx = variant_sample_idx * G + variant_gene_idx  # [V]

        # Allocate pooled embedding for every (sample, gene)
        gene_sample_embed = x.new_zeros(S * G, d_phi)  # [S*G, d_phi]

        # Sum embeddings of all variants belonging to the same (sample, gene)
        gene_sample_embed.index_add_(0, flat_idx, x)  # pooled sum

        # # Reshape back to [S, G, d_phi]
        gene_sample_embed = gene_sample_embed.view(S, G, d_phi)  # [S, G, d_phi]

        # ----------------------
        # 3) ρ-network over [S, G, d_phi] in batch

        counts = x.new_zeros(S * G)
        counts.index_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=x.dtype))
        has_variant = counts.view(S, G) > 0  # boolean mask: True where ≥1 variant
        # ----------------------
        h = gene_sample_embed  # [S, G, d_phi]

        for layer in self.rho_layers:
            residual = h
            h = layer["linear"](
                h
            )  # Linear works on last dim: [..., d_in] -> [..., d_out]
            if "batchnorm" in layer:
                h = layer["batchnorm"](h)
            if "dropout" in layer:
                h = layer["dropout"](h)
            h = layer["activation"](h)
            if self.use_skip_connection and (h.shape == residual.shape):
                h = h + residual
        # Final output: per (sample, gene) score
        gene_scores = self.rho_output(h).squeeze(-1)
        gene_scores = gene_scores * has_variant

        return gene_scores


# --- DeepSetAgg Class (Retained) ---
class DeepSetAggPhiOnly(lt.LightningModule):
    """
    Class containing the gene impairmenDt module (Psi) used for burden computation.

    Variants (annotations) are embedded (Phi), aggregated (Pool), and scored (Rho).
    """

    def __init__(
        self,
        n_annotations: int,
        phi_layers: int,
        phi_hidden_dim: int,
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
        for i in range(phi_layers - 1):
            print("adding phi layer")
            layer = nn.ModuleDict(
                {
                    "linear": nn.Linear(phi_input_dim, phi_hidden_dim),
                    "activation": self.activation,
                }
            )
            if use_batchnorm:
                layer["batchnorm"] = nn.LayerNorm(phi_hidden_dim)
            if dropout is not None:
                if dropout > 0:
                    layer["dropout"] = nn.Dropout(p=dropout)
            self.phi_layers.append(layer)
            phi_input_dim = phi_hidden_dim  # update for next layer

        # setup permutation-invariant aggregation function
        if pool not in ("sum", "max"):
            raise ValueError(f"Unknown pooling operation {pool}")
        print("adding final phi layer")
        self.phi_output = nn.Linear(phi_input_dim, self.output_dim)
        print(self.phi_layers)
        self.pool = pool

    def forward(self, batch) -> torch.Tensor:
        """
        Fully vectorized forward:
        - φ: per-variant MLP
        - pooling: sum over variants per (sample, gene)
        - ρ: per-gene MLP in batch
        Returns:
            gene_scores: [S, G] tensor (S = #samples, G = #genes)
        """

        # ----------------------
        # 1) φ-network on all variants at once
        # ----------------------
        x_phi = batch["annotations"]  # [V, d_in], V = #variants
        device = x_phi.device
        for layer in self.phi_layers:
            residual = x_phi
            x_phi = layer["linear"](x_phi)
            if "batchnorm" in layer:
                x_phi = layer["batchnorm"](x_phi)
            if "dropout" in layer:
                x_phi = layer["dropout"](x_phi)
            x_phi = layer["activation"](x_phi)
            if self.use_skip_connection and (x_phi.shape == residual.shape):
                x_phi = x_phi + residual

        x = x_phi  # [V, d_phi]
        x = self.phi_output(x)
        # ----------------------
        # 2) Pool variants → (sample, gene) embeddings (sum)
        # ----------------------
        # Required: global indices for each variant
        #   variant_sample_idx: [V] in [0, S-1]
        #   variant_gene_idx:   [V] in [0, G-1]
        variant_sample_idx = batch["variant_sample_idx"].to(device).long()  # [V]
        variant_gene_idx = batch["variant_gene_idx"].to(device).long()  # [V]

        # Infer dimensions
        if "phenotypes" in batch.keys():
            S = batch["phenotypes"].shape[0]  # number of samples
            G = batch["phenotypes"].shape[1]  # number of genes  (or self.n_genes)
        else:
            S = batch["n_samples"]
            G = batch["n_genes"]
        V, d_phi = x.shape

        # Flatten (sample, gene) into a single index: flat = sample * G + gene
        # only for observed pairs
        flat_idx = variant_sample_idx * G + variant_gene_idx  # [V]

        # Allocate pooled embedding for every (sample, gene)
        gene_sample_embed = x.new_zeros(S * G, d_phi)  # [S*G, d_phi]

        # Sum embeddings of all variants belonging to the same (sample, gene)
        gene_sample_embed.index_add_(0, flat_idx, x)  # pooled sum

        # # Reshape back to [S, G, d_phi]
        gene_sample_embed = gene_sample_embed.view(S, G, d_phi)  # [S, G, d_phi]
        gene_sample_embed = gene_sample_embed.squeeze(-1)

        # ----------------------
        # 3) ρ-network over [S, G, d_phi] in batch

        counts = x.new_zeros(S * G)
        counts.index_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=x.dtype))
        has_variant = counts.view(S, G) > 0  # boolean mask: True where ≥1 variant
        # ----------------------

        gene_scores = gene_sample_embed * has_variant

        return gene_scores

    def score_variants(self, annotations: torch.Tensor) -> torch.Tensor:
        x = annotations
        for layer in self.phi_layers:
            residual = x
            x = layer["linear"](x)
            if "batchnorm" in layer:
                x = layer["batchnorm"](x)
            if "dropout" in layer:
                x = layer["dropout"](x)
            x = layer["activation"](x)
            if self.use_skip_connection and (x.shape == residual.shape):
                x = x + residual
        return self.phi_output(x)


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
        # lambda_plof: float = 0,
        betas=None,
        phi_only: bool = False,
        **kwargs,
    ):
        """
        Initialize the DeepRvat model (BaseModel logic integrated).
        """
        super().__init__()

        # --- BaseModel INIT: Hyperparameter Saving & Metric Setup ---
        self.save_hyperparameters(config)
        self.save_hyperparameters(kwargs)
        self.save_hyperparameters("n_annotations", "n_genes", "agg_only", "stage")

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
        elif phi_only:
            self.agg_model = DeepSetAggPhiOnly(
                self.hparams.n_annotations,
                self.hparams.phi_layers,
                self.hparams.phi_hidden_dim,
                activation,
                pool,
                dropout=dropout,
                use_skip_connection=use_skip_connection,
                use_batchnorm=use_batchnorm,
            )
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
        if betas is not None:
            logger.info(f"fixing betas: {betas}")
            assert betas.shape[0] == total_genes
            self.gene_weights_beta = nn.Parameter(betas, requires_grad=False)
            # self.bias_single_gene = nn.Parameter(
            #     torch.zeros(total_genes), requires_grad=False
            # )
            self.bias_single_gene = nn.Parameter(torch.randn(total_genes) * 0.01)
        else:
            self.gene_weights_beta = nn.Parameter(torch.randn(total_genes) * 0.01)
            self.bias_single_gene = nn.Parameter(torch.zeros(total_genes))
        # Ensure parameters are on the correct device if already set
        if hasattr(self, "device"):
            self.gene_weights_beta.data = self.gene_weights_beta.data.to(self.device)
            self.bias_single_gene.data = self.bias_single_gene.data.to(self.device)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        Function used to setup an optimizer and scheduler by their
        parameters which are specified in config
        """
        optimizer_config = self.hparams["optimizer"]
        optimizer_class = getattr(torch.optim, optimizer_config["type"])
        optim_cfg = optimizer_config.get("config", {}).copy()
        # AdamW's own default, so configs that never mention weight_decay keep the
        # regularization they had before the decay/no-decay split was introduced
        weight_decay = optim_cfg.pop("weight_decay", 0.01)

        decay_params = []
        no_decay_params = []
        decay_params_keys = []
        no_decay_params_keys = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 1 or name.endswith(".bias"):
                no_decay_params.append(param)
                no_decay_params_keys.append(name)
            else:
                decay_params.append(param)
                decay_params_keys.append(name)

        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        logger.info(
            f"No decay params: {no_decay_params_keys}, decay params: {decay_params_keys}"
        )
        optimizer = optimizer_class(param_groups, **optim_cfg)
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
        all_scores = self.agg_model(batch)
        # all_scores = get_full_score_matrix(batch, gene_scores_list)

        y_true = batch["phenotypes"]
        phenotype_mask = batch["phenotype_mask"]

        self.validation_step_outputs.append(
            {
                "gene_scores": all_scores,
                "y_true": y_true,
                "phenotype_mask": phenotype_mask,
                # per-gene pLoF anchor (sumstats batches only); orients y_true for the
                # rank metrics, since val genes have no trained beta to carry the sign
                "beta1": batch.get("beta1"),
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
            [batch["phenotype_mask"] for batch in self.validation_step_outputs],
            dim=0,
        )
        all_scores = torch.cat(
            [batch["gene_scores"] for batch in self.validation_step_outputs],
            dim=0,
        )
        # genes are the column axis and every val batch spans the same genes, so any
        # batch's beta1 serves
        beta1 = self.validation_step_outputs[0]["beta1"]
        self.validation_step_outputs.clear()

        top_k = get_hparam(self, "val_top_k", 5)

        results = dict()
        results["MSE"] = torch.tensor(1, device=self.device)  # TODO fix

        corrs = []
        spearmans = []
        top_k_effects = []
        for i in range(all_y_true.shape[1]):  # for each gene
            phenotype_mask = all_phenotype_mask[:, i]

            y_true = all_y_true[:, i][phenotype_mask]
            y_pred = all_scores[:, i][phenotype_mask]

            if y_true.numel() < 2:
                logger.warning(
                    f"Not enough samples with phenotype for gene index {i} to compute correlation."
                )
                # corrs.append(torch.tensor(float("nan"), device=y_true.device))
                continue
            mat = torch.stack([y_true, y_pred], dim=0)
            corr = torch.corrcoef(mat)[0, 1]
            corrs.append(corr)

            if beta1 is None:
                continue
            # effect relative to the gene's pLoF effect: sign-aligned with the score
            # (as in training, where y_hat = score * beta1) and comparable across genes
            # y_rel = y_true / beta1[i]
            y_rel = y * beta1[j].sign()
            spearmans.append(_spearman(y_rel, y_pred))
            # genes with <= k variants would just return their mean effect
            if y_true.numel() > top_k:
                top_idx = torch.topk(y_pred, top_k).indices
                top_k_effects.append(y_rel[top_idx].mean())

        abs_corrs = torch.abs(torch.stack(corrs))  # [G]
        name = "avg_abs_correlation"
        results[name] = abs_corrs.mean(dim=0)
        self.log(f"val_{name}", results[name])

        if spearmans:
            # constant predictions within a gene give NaN; leave those genes out
            name = "avg_spearman"
            results[name] = torch.stack(spearmans).nanmean()
            self.log(f"val_{name}", results[name])
        if top_k_effects:
            name = f"avg_top{top_k}_rel_effect"
            results[name] = torch.stack(top_k_effects).mean()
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

    def _move_batch_to_device(self, batch, device):
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)
        return batch

    def _select_gene_params(self, batch):
        gene_idx = batch.get("gene_idx")
        if gene_idx is None:
            return self.gene_weights_beta, self.bias_single_gene
        if not torch.is_tensor(gene_idx):
            gene_idx = torch.tensor(gene_idx, device=self.device)
        gene_idx = gene_idx.to(self.device).long()
        return self.gene_weights_beta[gene_idx], self.bias_single_gene[gene_idx]

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """
        Calculates the Single-Gene Training Objective (L_Single, Total) including
        MSE and Biologically Informed Regularization terms.
        """
        batch = self._move_batch_to_device(batch, self.device)
        all_scores = self.agg_model(batch)

        # all_scores = get_full_score_matrix(batch, gene_scores_list)

        phenotype_mask = batch["phenotype_mask"]
        y_true = batch["phenotypes"]

        gene_weights_beta, bias_single_gene = self._select_gene_params(batch)
        y_hat = all_scores * gene_weights_beta + bias_single_gene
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
            f"train_{self.hparams.metrics['loss']}",
            loss,
            on_step=True,
            on_epoch=True,
            batch_size=batch["n_samples"],
        )

        if torch.isnan(loss):
            logger.debug("NaNs found in training loss")
            raise RuntimeError("NaNs found in training loss")

        return loss

    @staticmethod
    def _log_grad_norm_impl(module, total_norm):
        module.log("grad_norm", total_norm, on_step=True, prog_bar=True)

    def on_after_backward(self):
        log_every = get_hparam(self, "grad_norm_log_every_n_steps", 0)
        if not log_every or (self.global_step % log_every) != 0:
            return

        total_norm_sq = 0.0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2).item()
                total_norm_sq += param_norm * param_norm
        total_norm = total_norm_sq**0.5

        try:
            import torch._dynamo as dynamo

            log_fn = dynamo.disable(self._log_grad_norm_impl)
        except Exception:
            log_fn = self._log_grad_norm_impl

        log_fn(self, total_norm)
