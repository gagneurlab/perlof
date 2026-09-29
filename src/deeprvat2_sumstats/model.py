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


def _gene_metrics(scores, y_true, mask, beta1, top_k: int) -> dict:
    """Per-gene agreement between gene scores and effects, without the prefix
    (see `DeepSet.on_validation_epoch_end`).

    `mask` may be the val batch's bool mask or the train batch's float weights.
    All genes are computed at once with segment sums over the variants; genes
    with fewer than 2 variants are left out.
    """
    rows, gene = (mask > 0).nonzero(as_tuple=True)
    # float32: under bf16-mixed the scores arrive as bf16, which holds integers
    # exactly only up to 256 and would round the ranks of larger genes
    y = y_true[rows, gene].float()
    s = scores[rows, gene].float()
    G = y_true.shape[1]
    counts = torch.bincount(gene, minlength=G)
    ok = counts >= 2
    if not ok.all():
        logger.warning(f"{int((~ok).sum())} gene(s) with fewer than 2 variants; skipped")

    metrics = {
        "avg_abs_correlation": _segment_pearson(y, s, gene, counts)[ok].abs().mean()
    }
    if beta1 is None:
        return metrics
    beta1 = beta1.float()
    # Sign-aligned with the score and comparable across genes
    y_rel = y * beta1.sign()[gene]
    y_beta_rel = y / beta1[gene]
    metrics["avg_correlation"] = _segment_pearson(y_rel, s, gene, counts)[ok].nanmean()
    metrics["avg_spearman"] = _segment_pearson(
        _segment_rank(y_rel, gene, counts), _segment_rank(s, gene, counts), gene, counts
    )[ok].nanmean()

    big = counts > top_k  # with <= k variants this is just the gene mean
    if big.any():
        # the k top-scored variants of each gene; ties broken by row order
        order = _sort_by_group(-s, gene)
        top = _position_in_group(gene[order], counts) < top_k
        g_top = gene[order][top]
        for key, values in [("effect", y_rel), ("rel_effect", y_beta_rel)]:
            mean = y.new_zeros(G).index_add_(0, g_top, values[order][top]) / top_k
            metrics[f"avg_top{top_k}_{key}"] = mean[big].mean()
    return metrics


def _ivw_mse_free_bias(phi, target, weight, gene_idx, beta1) -> torch.Tensor:
    """Mean over genes of Σ_k w_k (β̂_k − β1_j·φ_k − b̂_j)² / Σ_k w_k, where b̂_j is
    the gene's weighted mean residual (the b_j that minimises the gene's term)."""
    phi, target, weight = phi.float(), target.float(), weight.float()
    gene_idx = gene_idx.long()
    G = beta1.shape[0]
    resid = target - beta1[gene_idx].float() * phi
    total_w = weight.new_zeros(G).index_add_(0, gene_idx, weight)
    b_hat = weight.new_zeros(G).index_add_(0, gene_idx, weight * resid) / total_w
    sq = weight * (resid - b_hat[gene_idx]) ** 2
    per_gene = weight.new_zeros(G).index_add_(0, gene_idx, sq) / total_w
    return per_gene[total_w > 0].mean()


def _sort_by_group(values: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """Permutation that sorts by group, then by value within the group (stable)."""
    order = torch.argsort(values, stable=True)
    return order[torch.argsort(group[order], stable=True)]


def _position_in_group(sorted_group: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """0-based position of each element within its group, for elements sorted by
    group; `counts` are the group sizes."""
    starts = counts.cumsum(0) - counts
    return torch.arange(sorted_group.numel(), device=sorted_group.device) - starts[sorted_group]


def _segment_pearson(a, b, group, counts) -> torch.Tensor:
    """Pearson r(a, b) within each group, [G]; NaN for a constant group."""
    G = counts.numel()
    n = counts.clamp(min=1).to(a.dtype)
    seg_sum = lambda v: a.new_zeros(G).index_add_(0, group, v)  # noqa: E731
    a = a - (seg_sum(a) / n)[group]
    b = b - (seg_sum(b) / n)[group]
    r = seg_sum(a * b) / torch.sqrt(seg_sum(a * a) * seg_sum(b * b))
    return r.clamp(-1, 1)  # as torch.corrcoef; NaN stays NaN


def _segment_rank(x: torch.Tensor, group: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """1-based ranks within each group, ties averaged (scipy's
    `rankdata(method="average")` per group).

    Ties matter here: variants with identical annotations get identical scores.
    """
    order = _sort_by_group(x, group)
    xs, gs = x[order], group[order]
    new_tie = torch.ones_like(xs, dtype=torch.bool)
    new_tie[1:] = (gs[1:] != gs[:-1]) | (xs[1:] != xs[:-1])
    tie_id = new_tie.cumsum(0) - 1
    pos = _position_in_group(gs, counts).to(x.dtype)
    # every member of a tie group gets the mean of the group's positions
    n_ties = int(tie_id[-1]) + 1 if xs.numel() else 0
    tie_sum = x.new_zeros(n_ties).index_add_(0, tie_id, pos)
    tie_n = x.new_zeros(n_ties).index_add_(0, tie_id, torch.ones_like(pos))
    ranks = torch.empty_like(x)
    ranks[order] = (tie_sum / tie_n)[tie_id] + 1
    return ranks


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
        # last train batch, re-scored in on_validation_epoch_end for the train_* metrics
        self._train_batch = None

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

        self.validation_step_outputs.append(
            {
                "gene_scores": all_scores,
                "y_true": batch["phenotypes"],
                "phenotype_mask": batch["phenotype_mask"],
                # per-gene pLoF anchor (sumstats batches only); orients y_true for the
                # rank metrics, since val genes have no trained beta to carry the sign
                "beta1": batch.get("beta1"),
                # per-variant score, effects and weights (sumstats batches only), for
                # val_MSE_epoch. One sample is one variant, so its row holds its score.
                "phi": all_scores[
                    batch["variant_sample_idx"].long(), batch["variant_gene_idx"].long()
                ],
                "target": batch.get("target"),
                "weight": batch.get("weight"),
                "gene_idx": batch["variant_gene_idx"],
            }
        )

    def on_validation_epoch_end(self):
        """Per-gene agreement between the gene scores and the measured effects, on
        the val genes (`val_*`) and, once training has started, on the last train
        batch (`train_*`, scored in eval mode, so without dropout).

        Per gene j, β̂_k·sign(β1_j) is the effect sign-aligned with the gene's pLoF
        effect, and β̂_k / β1_j the effect as a fraction of it. Each metric is a mean
        over genes; genes with a NaN value (constant scores) are left out of the
        signed correlations. All but the first need beta1 (sumstats batches).

        * avg_abs_correlation: |Pearson r(β̂_k, φ_k)|.
        * avg_correlation: Pearson r(β̂_k·sign(β1_j), φ_k), signed: a gene where φ ranks
          variants against the direction of its pLoF effect counts negatively.
        * avg_spearman: Spearman r(β̂_k·sign(β1_j), φ_k).
        * avg_top{k}_effect: mean β̂_k·sign(β1_j) of the gene's k top-scored variants,
          in the (per-trait standardised) units of the effects.
        * avg_top{k}_rel_effect: mean β̂_k / β1_j of the gene's k top-scored variants,
          i.e. as a fraction of the gene's pLoF effect, comparable across genes.
        * val_MSE_epoch: the IVW-weighted per-gene MSE of ŷ = β1_j·φ + b̂_j on the val
          genes. Val genes have no learned b_j, so b̂_j is the closed-form optimum,
          the weighted mean residual of the gene.

        The two top-k metrics are computed only for genes with more than k variants.
        """
        outputs = self.validation_step_outputs
        cat = lambda k: torch.cat([o[k] for o in outputs])  # noqa: E731
        # genes are the column axis and every val batch spans the same genes, so any
        # batch's beta1 serves
        beta1 = outputs[0]["beta1"]
        top_k = get_hparam(self, "val_top_k", 5)

        results = _gene_metrics(
            cat("gene_scores"), cat("y_true"), cat("phenotype_mask"), beta1, top_k
        )
        if (
            beta1 is not None
            and outputs[0]["target"] is not None
            and outputs[0]["weight"] is not None
        ):
            results["MSE_epoch"] = _ivw_mse_free_bias(
                cat("phi"), cat("target"), cat("weight"), cat("gene_idx"), beta1
            )
        outputs.clear()

        for name, value in results.items():
            self.log(f"val_{name}", value)

        if self._train_batch is not None:
            batch = self._train_batch
            with torch.no_grad():
                scores = self.agg_model(batch)
            train_metrics = _gene_metrics(
                scores,
                batch["phenotypes"],
                batch["phenotype_mask"],
                batch.get("beta1"),
                top_k,
            )
            for name, value in train_metrics.items():
                self.log(f"train_{name}", value)

        results["MSE"] = torch.tensor(1, device=self.device)  # TODO fix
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
        self._train_batch = batch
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
