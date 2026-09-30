"""The CADD v1.7 (GRCh38) model features, rebuilt in polars from the annotation columns of
CADD's pre-scored ``incl_anno`` table.

A port of the preprocessing in kircherlab/CADD-scripts (v1.7):

* ``config/impute_GRCh38_v1.7.cfg`` -- which tracks the model uses;
* ``src/scripts/lib/tracks.py`` -- per track: NA value, transformation, missingness
  indicator, categories. The GRCh38 conservation tracks (``*38``) carry their own NA
  values, which are the ones used here (and the ones in the v1.7 release notes);
* ``src/scripts/trackTransformation.py -b`` -- what the model actually sees: categories
  one-hot, a value that is missing *or fails to parse / transform* replaced by the NA
  value, one indicator per ``indicator`` track (1 = was missing), and the ``combined``
  tracks, i.e. the one-hot consequence times each child track (``conseq-scores``) and
  the one-hot splice-site type times the splice distance (``splicetype2dst``).

The model (sklearn logistic regression, L2, C=1, 13 L-BFGS iterations) is shipped with
CADD-scripts as ``(LogisticRegression, StandardScaler)``. The scaler has
``with_mean=False, copy=False``: ``predictSKmodel.py`` discards the return value of
``scaler.transform``, but the transform works in place, so the model sees every column
divided by its SD over CADD's training variants, uncentred. `build_cadd_feature_table`
writes the columns scaled the same way (`load_cadd_model`); the tests reproduce
CADD's own raw scores from them (CADD-scripts ``test/output_inclAnno_GRCh38``).

One annotation line per (variant, gene): CADD scores every transcript/feature line and
reports the variant's score from the best line (``max_line_hierarchy.py``: the most
severe consequence class, then the highest score). Per-line scores are not in the
table, so within the class we take the highest ``ConsScore``, and we restrict to lines
of the gene being trained on when there are any. As CADD does, missing
Grantham/PolyPhen/SIFT values are filled from another line of the same variant.
"""

import logging
import math
from pathlib import Path

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

PREFIX = "cadd_"

NUCLEOTIDES = ["A", "C", "G", "T", "N"]
TRANSITIONS = {("C", "T"), ("T", "C"), ("G", "A"), ("A", "G")}
AMINOACIDS = ["*", "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
              "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y", "unknown"]
# only the exchanges reachable by a single base change (tracks.py)
AMINOACID_EXCHANGES = [
    '*-C', '*-E', '*-G', '*-K', '*-L', '*-Q', '*-R', '*-S', '*-W', '*-Y', 'A-D',
    'A-E', 'A-G', 'A-P', 'A-S', 'A-T', 'A-V', 'C-*', 'C-F', 'C-G', 'C-R', 'C-S',
    'C-W', 'C-Y', 'D-A', 'D-E', 'D-G', 'D-H', 'D-N', 'D-V', 'D-Y', 'E-*', 'E-A',
    'E-D', 'E-G', 'E-K', 'E-Q', 'E-V', 'F-C', 'F-I', 'F-L', 'F-S', 'F-V', 'F-Y',
    'G-*', 'G-A', 'G-C', 'G-D', 'G-E', 'G-R', 'G-S', 'G-V', 'G-W', 'H-D', 'H-L',
    'H-N', 'H-P', 'H-Q', 'H-R', 'H-Y', 'I-F', 'I-K', 'I-L', 'I-M', 'I-N', 'I-R',
    'I-S', 'I-T', 'I-V', 'K-*', 'K-E', 'K-I', 'K-M', 'K-N', 'K-Q', 'K-R', 'K-T',
    'L-*', 'L-F', 'L-H', 'L-I', 'L-M', 'L-P', 'L-Q', 'L-R', 'L-S', 'L-V', 'L-W',
    'M-I', 'M-K', 'M-L', 'M-R', 'M-T', 'M-V', 'N-D', 'N-H', 'N-I', 'N-K', 'N-S',
    'N-T', 'N-Y', 'P-A', 'P-H', 'P-L', 'P-Q', 'P-R', 'P-S', 'P-T', 'Q-*', 'Q-E',
    'Q-H', 'Q-K', 'Q-L', 'Q-P', 'Q-R', 'R-*', 'R-C', 'R-G', 'R-H', 'R-I', 'R-K',
    'R-L', 'R-M', 'R-P', 'R-Q', 'R-S', 'R-T', 'R-W', 'S-*', 'S-A', 'S-C', 'S-F',
    'S-G', 'S-I', 'S-L', 'S-N', 'S-P', 'S-R', 'S-T', 'S-W', 'S-Y', 'T-A', 'T-I',
    'T-K', 'T-M', 'T-N', 'T-P', 'T-R', 'T-S', 'V-A', 'V-D', 'V-E', 'V-F', 'V-G',
    'V-I', 'V-L', 'V-M', 'W-*', 'W-C', 'W-G', 'W-L', 'W-R', 'W-S', 'Y-*', 'Y-C',
    'Y-D', 'Y-F', 'Y-H', 'Y-N', 'Y-S',
    'A-A', 'C-C', 'D-D', 'E-E', 'F-F', 'G-G', 'H-H', 'I-I', 'K-K', 'L-L', 'N-N',
    'P-P', 'Q-Q', 'R-R', 'S-S', 'T-T', 'V-V', 'Y-Y',
]
CONSEQUENCES = ["3PRIME_UTR", "5PRIME_UTR", "DOWNSTREAM", "INTERGENIC", "INTRONIC",
                "NONCODING_CHANGE", "INFRAME", "FRAME_SHIFT", "NON_SYNONYMOUS",
                "REGULATORY", "CANONICAL_SPLICE", "SPLICE_SITE", "STOP_GAINED",
                "STOP_LOST", "SYNONYMOUS", "UPSTREAM"]

# (categories, NA value); `type`, `ref`, `alt` and `nuccomb` come from the variant id
CATEGORICAL = {
    "type": (["SNV", "INS", "DEL"], None),
    "ref": (NUCLEOTIDES, "N"),
    "alt": (NUCLEOTIDES, "N"),
    "consequence": (CONSEQUENCES, "INTERGENIC"),
    "domain": (["ncoils", "sigp", "lcompl", "ndomain", "hmmpanther", "other", "UD"], "UD"),
    "dst2spltype": (["DONOR", "ACCEPTOR", "unknown"], "unknown"),
    "oaa": (AMINOACIDS, "unknown"),
    "naa": (AMINOACIDS, "unknown"),
    "polyphencat": (["benign", "possibly_damaging", "probably_damaging", "unknown", "UD"], "UD"),
    "siftcat": (["deleterious", "tolerated", "unknown", "UD"], "UD"),
    "ensembleregulatoryfeature": (
        ["Promoter", "TF binding site", "Enhancer", "Promoter Flanking Region",
         "CTCF Binding Site", "Open chromatin", "NA"],
        "NA",
    ),
    "roulette-filter": (["low", "SFS_bump", "TFBS", "N", "high"], "N"),
    "nuccomb": (
        [f"{a}-{b}" for a in NUCLEOTIDES[:-1] for b in NUCLEOTIDES[:-1] if a != b] + ["N-N"],
        "N-N",
    ),
    "aacomb": (AMINOACID_EXCHANGES + ["NA"], "NA"),
}

# Plain numeric tracks: NA value. Anything that does not parse gets it.
_NUMERIC_NA = {
    "gc": 0.42, "cpg": 0.02,
    # the GRCh38 tracks (priPhCons38 & co. in the impute config)
    "priphcons": 0.0, "mamphcons": 0.0, "verphcons": 0.0,
    "priphylop": -0.029, "mamphylop": -0.005, "verphylop": 0.042,
    "gerpn": 3.0, "gerps": -0.2, "gerprs": 0.0,
    "bstatistic": 800.0,
    "mirsvr-score": 0.0, "mirsvr-e": 0.0, "mirsvr-aln": 0.0, "targetscan": 0.0,
    "toverlapmotifs": 0.0, "motifdist": 0.0, "motifecount": 0.0,
    "motifehipos": 0.0, "motifescorechng": 0.0,
    "cdnapos": 0.0, "relcdnapos": 0.0, "cdspos": 0.0, "relcdspos": 0.0,
    "protpos": 0.0, "relprotpos": 0.0,
    "dst2splice": 0.0, "grantham": 0.0,
    **{f"chmm_e{i}": 1.92 for i in range(1, 26)},
    "dbscsnv-ada_score": 0.0, "dbscsnv-rf_score": 0.0,
    "spliceai-acc-gain": 0.0, "spliceai-acc-loss": 0.0,
    "spliceai-don-gain": 0.0, "spliceai-don-loss": 0.0,
    "esmscoremissense": 0.0, "esmscoreinframe": 0.0, "esmscoreframeshift": 0.0,
    "aparent2": -0.0013, "zoopriphylop": 0.0050, "zooverphylop": -0.1460,
    "zoorocc": 0.0, "zoouce": 0.0,
    "roulette-mr": 0.0940, "roulette-ar": 0.1050,
}

# ENCODE: min(log10(x + 1), cap), NA value (already on the log scale)
_ENCODE = {
    "encodeh3k4me1-sum": (1.74, 0.76), "encodeh3k4me1-max": (1.24, 0.37),
    "encodeh3k4me2-sum": (2.16, 0.73), "encodeh3k4me2-max": (1.53, 0.37),
    "encodeh3k4me3-sum": (2.24, 0.81), "encodeh3k4me3-max": (1.56, 0.38),
    "encodeh3k9ac-sum": (2.00, 0.82), "encodeh3k9ac-max": (1.44, 0.41),
    "encodeh3k9me3-sum": (2.24, 0.81), "encodeh3k9me3-max": (1.56, 0.38),
    "encodeh3k27ac-sum": (2.02, 0.74), "encodeh3k27ac-max": (1.53, 0.36),
    "encodeh3k27me3-sum": (1.67, 0.93), "encodeh3k27me3-max": (1.15, 0.47),
    "encodeh3k36me3-sum": (1.78, 0.71), "encodeh3k36me3-max": (1.12, 0.39),
    "encodeh3k79me2-sum": (2.02, 0.64), "encodeh3k79me2-max": (1.34, 0.34),
    "encodeh4k20me1-sum": (1.55, 0.88), "encodeh4k20me1-max": (1.08, 0.47),
    "encodeh2afz-sum": (1.82, 0.90), "encodeh2afz-max": (1.17, 0.42),
    "encodednase-sum": (2.0, 0.0), "encodednase-max": (1.5, 0.0),
    "encodetotalrna-sum": (3.0, 0.0), "encodetotalrna-max": (2.0, 0.0),
}

# neighbouring-variant counts, zero for non-SNVs
_DENSITY = [f"{k}{w}bp" for w in (100, 1000, 10000) for k in ("freq", "rare", "sngl")]
# log10 ratios of those counts: (numerator, denominator, NA value)
_DENSITY_RATIO = {
    "mw-relfreq1": ("freq100bp", "freq1000bp", -0.5),
    "mw-relfreq2": ("freq100bp", "freq10000bp", -1.5),
    "mw-relfreq3": ("freq1000bp", "freq10000bp", -1.0),
    "mw-relrare1": ("rare100bp", "rare1000bp", -1.0),
    "mw-relrare2": ("rare100bp", "rare10000bp", -2.0),
    "mw-relrare3": ("rare1000bp", "rare10000bp", -1.0),
    "mw-relsngl1": ("sngl100bp", "sngl1000bp", -1.0),
    "mw-relsngl2": ("sngl100bp", "sngl10000bp", -2.0),
    "mw-relsngl3": ("sngl1000bp", "sngl10000bp", -1.0),
}
_MMSPLICE = {
    "mmsplice-acceptorintron": "mmsp_acceptorintron",
    "mmsplice-acceptor": "mmsp_acceptor",
    "mmsplice-exon": "mmsp_exon",
    "mmsplice-donor": "mmsp_donor",
    "mmsplice-donorintron": "mmsp_donorintron",
}
_REGSEQ_NA = {
    "regseq_positivemax": 0.0, "regseq_positivemin": 1.0,
    "regseq_negativemax": 0.0, "regseq_negativemin": 1.0,
    "regseq_positivemean": 0.0, "regseq_negativemean": 0.0,
    "regseq_positivestd": 0.0, "regseq_negativestd": 0.0,
    "regseq_positive": 0.0, "regseq_negative": 0.0,
}
# Tracks with a missingness indicator. Tracks with a `shared_indicator` (chmm_e2..25,
# spliceai-acc-loss & co.) have none of their own: they cover the same regions.
INDICATOR_TRACKS = [
    "mirsvr-score", "targetscan", "chmm_e1", "cdnapos", "cdspos", "protpos",
    "grantham", "polyphenval", "siftval", "dist2mutation",
    "dbscsnv-ada_score", "dbscsnv-rf_score", "spliceai-acc-gain",
]
# `conseq-scores`: one-hot consequence times each of these (transformed) tracks
CONSEQ_CHILDREN = [
    "bstatistic", "cdnapos", "cdspos", "dst2splice", "gerpn",
    "gerps", "mamphcons", "mamphylop", "mindisttse", "mindisttss",
    "priphcons", "priphylop", "protpos", "relcdnapos", "relcdspos",
    "relprotpos", "verphcons", "verphylop", "dist2mutation",
    "freq100bp", "rare100bp", "sngl100bp",
    "freq1000bp", "rare1000bp", "sngl1000bp",
    "freq10000bp", "rare10000bp", "sngl10000bp",
    "spliceai-acc-gain", "spliceai-acc-loss", "spliceai-don-gain", "spliceai-don-loss",
    "mmsplice-acceptorintron", "mmsplice-acceptor", "mmsplice-exon",
    "mmsplice-donor", "mmsplice-donorintron",
    "esmscoremissense", "esmscoreinframe", "esmscoreframeshift",
    "aparent2",
    "zoopriphylop", "zooverphylop", "zoorocc", "zoouce",
    "roulette-mr", "roulette-ar",
]

# max_line_hierarchy.py: consequence classes, most severe first
_LINE_CLASSES = [
    ["NON_SYNONYMOUS", "SYNONYMOUS", "STOP_GAINED", "STOP_LOST", "FRAME_SHIFT",
     "INFRAME", "CANONICAL_SPLICE", "SPLICE_SITE", "NONCODING_CHANGE"],
    ["REGULATORY", "5PRIME_UTR", "3PRIME_UTR"],
    ["INTRONIC", "UPSTREAM", "DOWNSTREAM"],
]
_GPS_COLS = ["grantham", "polyphencat", "polyphenval", "siftcat", "siftval"]

# every raw CADD column the features are computed from (names lower-cased)
RAW_COLUMNS = sorted(
    set(_NUMERIC_NA) | set(_ENCODE) | set(_DENSITY) | set(_MMSPLICE.values())
    | {f"regseq{i}" for i in range(8)}
    | {"consequence", "domain", "dst2spltype", "oaa", "naa", "polyphencat",
       "polyphenval", "siftcat", "siftval", "ensembleregulatoryfeature",
       "roulette-filter", "gerprspval", "mindisttss", "mindisttse",
       "dist2mutation", "remapoverlaptf", "remapoverlapcl"}
)


def _clean(name):
    return name.replace("*", "stop").replace(" ", "_")


def _onehot_name(track, cat):
    return _clean(f"{PREFIX}{track}_{cat}")


def _numeric_tracks():
    """Scalar (non-categorical) model tracks, in a fixed order."""
    return (
        ["length", "istv"]
        + list(_NUMERIC_NA)
        + ["gerprspval", "mindisttss", "mindisttse", "polyphenval", "siftval",
           "dist2mutation", "remapoverlaptf", "remapoverlapcl"]
        + list(_ENCODE)
        + _DENSITY
        + list(_DENSITY_RATIO)
        + list(_MMSPLICE)
        + list(_REGSEQ_NA)
    )


def cadd_feature_columns(include_interactions=False, include_missing_flag=True):
    """Model input columns of the table written by `build_cadd_feature_table`.

    `include_interactions` adds CADD's `combined` tracks (16 consequences x 47 tracks,
    plus 3 splice types x splice distance). They are what lets CADD's *linear* model
    have consequence-specific slopes; an MLP can form those itself.
    `include_missing_flag` adds `cadd_missing` (no CADD line at all for the variant,
    i.e. indels, since the pre-scored table only holds SNVs) -- not a CADD feature, but
    without it those variants are indistinguishable from intergenic SNVs.
    """
    cols = [f"{PREFIX}{t}" for t in _numeric_tracks()]
    for track, (cats, _) in CATEGORICAL.items():
        cols += [_onehot_name(track, c) for c in cats]
    cols += [f"{PREFIX}{t}_is_na" for t in INDICATOR_TRACKS]
    if include_interactions:
        cols += interaction_columns()
    if include_missing_flag:
        cols.append(f"{PREFIX}missing")
    return cols


def interaction_columns():
    cats_c = CATEGORICAL["consequence"][0]
    cats_s = CATEGORICAL["dst2spltype"][0]
    return [
        _clean(f"{PREFIX}{c}_x_{child}") for child in CONSEQ_CHILDREN for c in cats_c
    ] + [_clean(f"{PREFIX}{s}_x_dst2splice") for s in cats_s]


# --------------------------------------------------------------------------------------
# feature transformation
# --------------------------------------------------------------------------------------


def _num(col):
    # a string column parses to null where CADD's float() would have raised
    return pl.col(col).cast(pl.Float64, strict=False)


def _impute(col, na, fn=lambda x: x, domain=None):
    """(value, was_missing): `fn(x)` where x parses and lies in `fn`'s domain, else `na`."""
    x = _num(col)
    ok = x.is_not_null() & x.is_not_nan()
    if domain is not None:
        ok = ok & domain(x)
    ok = ok.fill_null(False)
    return pl.when(ok).then(fn(x)).otherwise(pl.lit(na, pl.Float64)), ~ok


def _variant_fields():
    """type / ref / alt / length from the `id` (chr:pos:ref:alt)."""
    parts = pl.col("id").str.split(":")
    ref, alt = parts.list.get(2), parts.list.get(3)
    lr = ref.str.len_chars().cast(pl.Int64)
    la = alt.str.len_chars().cast(pl.Int64)
    vtype = (
        pl.when((lr == 1) & (la == 1)).then(pl.lit("SNV"))
        .when(la > lr).then(pl.lit("INS"))
        .when(lr > la).then(pl.lit("DEL"))
        .otherwise(pl.lit(None, pl.String))
    )
    return [
        vtype.alias("_type"),
        ref.alias("_ref"),
        alt.alias("_alt"),
        pl.min_horizontal((lr - la).abs(), pl.lit(49)).cast(pl.Float64).alias("_length"),
    ]


def transform_cadd_lines(lines):
    """One CADD annotation line per row (raw columns, lower-cased, or all-null for a
    variant without a line) plus `id` -> the model features of `cadd_feature_columns`,
    with the interaction terms.

    Mirrors `trackTransformation.py -b` track by track; see the module docstring.
    """
    lines = lines.with_columns(_variant_fields())
    snv = pl.col("_type") == "SNV"
    nonsyn = snv & (pl.col("consequence") == "NON_SYNONYMOUS")

    val, ind = {}, {}  # track -> transformed value / missingness expressions

    val["length"] = pl.col("_length")
    ref, alt = pl.col("_ref"), pl.col("_alt")
    is_ts = pl.lit(False)
    for a, b in TRANSITIONS:
        is_ts = is_ts | ((ref == a) & (alt == b))
    val["istv"] = pl.when(~snv).then(0.5).when(is_ts).then(0.0).otherwise(
        pl.when(ref.is_in(NUCLEOTIDES[:4]) & alt.is_in(NUCLEOTIDES[:4]) & (ref != alt))
        .then(1.0).otherwise(0.5)
    )

    for t, na in _NUMERIC_NA.items():
        val[t], ind[t] = _impute(t, na)
    val["gerprspval"], _ = _impute(
        "gerprspval", 0.0,
        lambda x: pl.when(x == 0).then(math.log(4.94066e-324)).otherwise(x.log()),
        domain=lambda x: x >= 0,
    )
    for t in ("mindisttss", "mindisttse"):
        val[t], _ = _impute(
            t, 5.5, lambda x: pl.min_horizontal((x + 10).log10(), pl.lit(5.5)),
            domain=lambda x: x + 10 > 0,
        )
    val["dist2mutation"], ind["dist2mutation"] = _impute(
        "dist2mutation", 0.0, lambda x: x.log(), domain=lambda x: x > 0
    )
    for t in ("remapoverlaptf", "remapoverlapcl"):
        val[t], _ = _impute(t, -0.5, lambda x: x.log10(), domain=lambda x: x > 0)
    for t, (cap, na) in _ENCODE.items():
        val[t], _ = _impute(
            t, na, lambda x, cap=cap: pl.min_horizontal((x + 1).log10(), pl.lit(cap)),
            domain=lambda x: x + 1 > 0,
        )
    for t, src in _MMSPLICE.items():
        val[t], _ = _impute(src, 0.0, lambda x: pl.min_horizontal(x, pl.lit(0.0)))

    # PolyPhen / SIFT: a missing score of a missense SNV gets a fixed value instead of
    # the NA value, and is then not flagged as missing
    for t, fill in (("polyphenval", 0.404), ("siftval", 0.22)):
        v, missing = _impute(t, 0.0)
        val[t] = pl.when(missing & nonsyn).then(fill).otherwise(v)
        ind[t] = missing & ~nonsyn

    for t in _DENSITY:
        v, _ = _impute(t, 0.0)
        val[t] = pl.when(snv).then(v).otherwise(0.0)
    for t, (num, den, na) in _DENSITY_RATIO.items():
        a, b = _num(num), _num(den)
        ok = a.is_not_null() & b.is_not_null() & (a > 0) & (b > 0)
        val[t] = (
            pl.when(~snv).then(0.0)
            .when(ok).then((a / b).log10())
            .otherwise(na)
        )

    # regulatory sequence CNN: summaries over the 7 cell lines, and the background model
    rs = [_num(f"regseq{i}") for i in range(7)]
    rs_ok = pl.all_horizontal([x.is_not_null() & x.is_not_nan() for x in rs])
    pos = [pl.when(x > 0).then(x).otherwise(0.0) for x in rs]
    neg = [pl.when(x < 0).then(x).otherwise(0.0) for x in rs]

    def _std(xs):
        m = pl.mean_horizontal(xs)
        return (pl.sum_horizontal([(x - m) ** 2 for x in xs]) / (len(xs) - 1)).sqrt()

    regseq = {
        "regseq_positivemax": pl.max_horizontal(pos),
        "regseq_positivemin": pl.min_horizontal(pos),
        "regseq_negativemax": pl.max_horizontal(neg),
        "regseq_negativemin": pl.min_horizontal(neg),
        "regseq_positivemean": pl.mean_horizontal(pos),
        "regseq_negativemean": pl.mean_horizontal(neg),
        "regseq_positivestd": _std(pos),
        "regseq_negativestd": _std(neg),
    }
    for t, e in regseq.items():
        val[t] = pl.when(rs_ok).then(e.abs()).otherwise(_REGSEQ_NA[t])
    x7 = _num("regseq7")
    x7_ok = x7.is_not_null() & x7.is_not_nan()
    val["regseq_positive"] = pl.when(x7_ok).then(pl.max_horizontal(x7, 0.0).abs()).otherwise(0.0)
    val["regseq_negative"] = pl.when(x7_ok).then(pl.min_horizontal(x7, 0.0).abs()).otherwise(0.0)

    # categoricals: a value outside the category list gets the NA category
    # "NA" is CADD's missing value; as null it takes the same paths as in tracks.py
    raw = {
        t: pl.col(t).cast(pl.String).replace("NA", None)
        for t in CATEGORICAL if t in RAW_COLUMNS
    }
    cat = {
        "type": pl.col("_type"),
        "ref": pl.when(snv).then(ref).otherwise(pl.lit("N")),
        "alt": pl.when(snv).then(alt).otherwise(pl.lit("N")),
        "nuccomb": pl.when(snv).then(pl.concat_str([ref, alt], separator="-"))
        .otherwise(pl.lit("N-N")),
        "oaa": pl.when(snv).then(raw["oaa"]).otherwise(pl.lit("unknown")),
        "naa": pl.when(snv).then(raw["naa"]).otherwise(pl.lit("unknown")),
        "aacomb": pl.when(snv).then(pl.concat_str([raw["oaa"], raw["naa"]], separator="-"))
        .otherwise(pl.lit("NA")),
    }
    for t, fill in (("polyphencat", "unknown"), ("siftcat", "unknown")):
        cat[t] = pl.when(nonsyn & raw[t].is_null()).then(pl.lit(fill)).otherwise(raw[t])
    for t in ("consequence", "domain", "dst2spltype", "ensembleregulatoryfeature",
              "roulette-filter"):
        cat[t] = raw[t]

    out = [pl.col("id")]
    for t in _numeric_tracks():
        out.append(val[t].cast(pl.Float32).alias(f"{PREFIX}{t}"))
    onehot = {}
    for t, (cats, na) in CATEGORICAL.items():
        c = cat[t]
        if na is not None:
            c = pl.when(c.is_in(cats)).then(c).otherwise(pl.lit(na))
        for k in cats:
            onehot[(t, k)] = (c == k).fill_null(False)
            out.append(onehot[(t, k)].cast(pl.Float32).alias(_onehot_name(t, k)))
    for t in INDICATOR_TRACKS:
        out.append(ind[t].cast(pl.Float32).alias(f"{PREFIX}{t}_is_na"))

    for child in CONSEQ_CHILDREN:
        for k in CATEGORICAL["consequence"][0]:
            out.append(
                (onehot[("consequence", k)].cast(pl.Float64) * val[child])
                .cast(pl.Float32).alias(_clean(f"{PREFIX}{k}_x_{child}"))
            )
    for k in CATEGORICAL["dst2spltype"][0]:
        out.append(
            (onehot[("dst2spltype", k)].cast(pl.Float64) * val["dst2splice"])
            .cast(pl.Float32).alias(_clean(f"{PREFIX}{k}_x_dst2splice"))
        )
    return lines.select(out)


# --------------------------------------------------------------------------------------
# CADD's own model: coefficients and feature scales
# --------------------------------------------------------------------------------------

CADD_MODEL_TSV = Path(__file__).parent / "resources" / "cadd_v1.7_GRCh38_model.tsv"



def load_cadd_model():
    """CADD v1.7's logistic regression: ``(coefs, intercept)``, where `coefs` has one
    row per model column (`feature`, `coef`, `scale`). The model's input is
    ``x / scale`` (StandardScaler with ``with_mean=False``, fitted on CADD's 31M
    training variants), and its raw score ``coef . (x / scale) + intercept``.
    Written by ``utils/annotation/cadd/extract_cadd_model.py``.
    """
    table = pl.read_csv(CADD_MODEL_TSV, separator="\t", comment_prefix="#")
    is_icpt = pl.col("feature") == "(intercept)"
    intercept = table.filter(is_icpt)["coef"].item()
    return table.filter(~is_icpt).select("feature", "coef", "scale"), intercept


def cadd_scale(features):
    """Divide CADD's model columns by CADD's SDs (columns not in the model untouched)."""
    coefs, _ = load_cadd_model()
    return features.with_columns(
        (pl.col(f).cast(pl.Float64) / s).cast(pl.Float32)
        for f, s in coefs.select("feature", "scale").iter_rows()
        if f in features.columns
    )


def cadd_raw_score(scaled=True):
    """Expression for CADD's raw score over all 1213 model columns, from columns already
    divided by CADD's SDs (`scaled`, as written by `build_cadd_feature_table`) or not."""
    coefs, intercept = load_cadd_model()
    return (
        pl.sum_horizontal(
            pl.col(f) * (c if scaled else c / s)
            for f, c, s in coefs.select("feature", "coef", "scale").iter_rows()
        )
        + intercept
    )


def cadd_linear_phi(anno_cols, activation="LeakyReLU", pool="sum"):
    """A linear phi network (``phi_layers: 1``) holding CADD's coefficients, for
    ``config["model"]["kwargs"]["agg_model"]``: its variant score is CADD's raw score
    on CADD-scaled inputs. Columns CADD does not have (`cadd_missing`) start at 0.
    Needs all 1213 CADD columns, i.e. the interaction terms included."""
    import torch

    from deeprvat2_sumstats.model import DeepSetAggPhiOnly

    coefs, intercept = load_cadd_model()
    coef = dict(coefs.select("feature", "coef").iter_rows())
    missing = set(coef) - set(anno_cols)
    if missing:
        raise ValueError(
            f"{len(missing)} CADD model columns are not inputs, e.g. {sorted(missing)[:3]}"
            " -- CADD's weights need INCLUDE_INTERACTIONS = True"
        )
    phi = DeepSetAggPhiOnly(
        len(anno_cols), phi_layers=1, phi_hidden_dim=1, activation=activation, pool=pool
    )
    with torch.no_grad():
        phi.phi_output.weight.copy_(
            torch.tensor([[coef.get(a, 0.0) for a in anno_cols]], dtype=torch.float32)
        )
        phi.phi_output.bias.fill_(intercept)
    return phi


# --------------------------------------------------------------------------------------
# table assembly
# --------------------------------------------------------------------------------------


def _scan_cadd(cadd_parquet):
    """CADD's pre-scored table with lower-cased column names, `#Chrom` -> `chrom`."""
    cadd = pl.scan_parquet(cadd_parquet)
    names = cadd.collect_schema().names()
    return cadd.rename({n: n.lower().lstrip("#") for n in names})


def cadd_lines_query(cadd_parquet, variant_ids):
    """Lazy: every CADD line of the variants `variant_ids` (chr:pos:ref:alt ids), with
    `id`, the columns the line choice and the features need, and `rawscore`/`phred`."""
    cadd = _scan_cadd(cadd_parquet)
    schema = cadd.collect_schema()
    missing = [c for c in RAW_COLUMNS + ["consscore", "featureid", "geneid"]
               if c not in schema]
    if missing:
        raise KeyError(f"CADD table lacks columns {missing}")
    variants = (
        pl.DataFrame({"id": variant_ids}).unique()
        .with_columns(pl.col("id").str.split(":").alias("_p"))
        .select(
            pl.col("_p").list.get(0).str.strip_prefix("chr").cast(schema["chrom"]).alias("chrom"),
            pl.col("_p").list.get(1).cast(schema["pos"]).alias("pos"),
            pl.col("_p").list.get(2).cast(schema["ref"]).alias("ref"),
            pl.col("_p").list.get(3).cast(schema["alt"]).alias("alt"),
        )
    )
    return (
        cadd.select("chrom", "pos", "ref", "alt", "geneid", "featureid", "consscore",
                    "rawscore", "phred", *RAW_COLUMNS)
        .join(variants.lazy(), on=["chrom", "pos", "ref", "alt"], how="semi")
        .with_columns(
            id=pl.concat_str(
                [pl.lit("chr"), pl.col("chrom").cast(pl.String), pl.lit(":"),
                 pl.col("pos").cast(pl.String), pl.lit(":"), pl.col("ref"),
                 pl.lit(":"), pl.col("alt")]
            )
        )
    )


def select_line_per_gene(keys, lines):
    """One CADD line per (`id`, `region`) of `keys`, see the module docstring.

    `lines` holds every CADD line of the variants in `keys` (with `id`). Lines of the
    gene itself are preferred; a variant whose gene has none (other Ensembl build, or an
    intergenic line only) falls back to the variant's best line overall.
    """
    klass = pl.lit(len(_LINE_CLASSES))
    for i, conseqs in reversed(list(enumerate(_LINE_CLASSES))):
        klass = pl.when(pl.col("consequence").is_in(conseqs)).then(i).otherwise(klass)

    # CADD carries Grantham/PolyPhen/SIFT over from the first line that has them when
    # the line it keeps has none -- all five together, keyed on Grantham
    has_gps = pl.col("grantham").cast(pl.Float64, strict=False).is_not_null()
    lines = lines.with_columns(
        [pl.col(c).filter(has_gps).first().over("id").alias(f"_gps_{c}") for c in _GPS_COLS]
    )
    cand = (
        keys.join(lines, on="id", how="left")
        .with_columns(
            _same_gene=(pl.col("geneid") == pl.col("region")).fill_null(False),
            _class=klass,
            _consscore=pl.col("consscore").cast(pl.Float64, strict=False),
        )
        .sort(
            ["id", "region", "_same_gene", "_class", "_consscore", "featureid"],
            descending=[False, False, True, False, True, False],
            nulls_last=True,
        )
        .unique(subset=["id", "region"], keep="first", maintain_order=True)
    )
    # only where another line of the variant has them; otherwise the line keeps its own
    no_gps = pl.col("grantham").cast(pl.Float64, strict=False).is_null() & (
        pl.col("_gps_grantham").is_not_null()
    )
    return cand.with_columns(
        [pl.when(no_gps).then(pl.col(f"_gps_{c}")).otherwise(pl.col(c)).alias(c)
         for c in _GPS_COLS]
    ).with_columns(
        _has_line=pl.col("geneid").is_not_null() | pl.col("consequence").is_not_null(),
    )


def build_cadd_feature_table(
    cadd_parquet,
    sumstats_parquet,
    annotation_parquet,
    output_path,
    plof_col="loftee_hc",
    include_interactions=False,
    cadd_scaling=True,
):
    """Write the CADD feature table for the training notebook.

    Rows: exactly the (`id`, `region`) pairs of `annotation_parquet` that occur in
    `sumstats_parquet`, so `load_sumstats_table`'s inner join keeps the same variants,
    genes and pLoF anchors as a run on the original annotations. `plof_col` is copied
    over from `annotation_parquet`: the anchor needs it, the model does not see it.
    `cadd_rawscore` / `cadd_phred` are CADD's own scores, for comparison only.
    With `cadd_scaling` the features are written divided by CADD's SDs, i.e. as CADD's
    model sees them; train on them with `standardize_annotations: false`.
    """
    keys = (
        pl.scan_parquet(annotation_parquet)
        .select("id", "region", plof_col)
        .join(
            pl.scan_parquet(sumstats_parquet).select("id", "region").unique(),
            on=["id", "region"],
            how="semi",
        )
        .unique(subset=["id", "region"])
        .collect()
    )
    logger.info("%d (id, region) pairs, %d variants", keys.height, keys["id"].n_unique())

    lines = (
        cadd_lines_query(cadd_parquet, keys["id"].unique())
        .drop("chrom", "pos", "ref", "alt")
        .collect(engine="streaming")
    )
    logger.info("%d CADD lines for %d variants", lines.height, lines["id"].n_unique())

    chosen = select_line_per_gene(keys, lines)
    n_line = int(chosen["_has_line"].sum())
    n_same = int(chosen["_same_gene"].sum())
    logger.info(
        "CADD line found for %d of %d pairs (%d on the pair's own gene); "
        "the remaining %d are flagged `cadd_missing`",
        n_line, chosen.height, n_same, chosen.height - n_line,
    )

    feats = transform_cadd_lines(chosen)
    if not include_interactions:
        feats = feats.drop(interaction_columns())
    if cadd_scaling:
        feats = cadd_scale(feats)
    table = pl.concat(
        [
            chosen.select(
                "id", "region", plof_col,
                pl.col("rawscore").cast(pl.Float32).alias("cadd_rawscore"),
                pl.col("phred").cast(pl.Float32).alias("cadd_phred"),
                (~pl.col("_has_line")).cast(pl.Float32).alias(f"{PREFIX}missing"),
            ),
            feats.drop("id"),
        ],
        how="horizontal",
    )
    expected = cadd_feature_columns(include_interactions)
    assert set(expected) <= set(table.columns), set(expected) - set(table.columns)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(output_path)
    logger.info("Wrote %d rows x %d features to %s", table.height, len(expected), output_path)
    return table


# --------------------------------------------------------------------------------------
# data prep: training on SNVs only
# --------------------------------------------------------------------------------------


def is_snv():
    """Expression: the variant `id` (chr:pos:ref:alt) is an SNV."""
    parts = pl.col("id").str.split(":")
    return (parts.list.get(2).str.len_chars() == 1) & (
        parts.list.get(3).str.len_chars() == 1
    )


def prepare_data_sumstats_cadd(config, anno_cols, seed_gene_val_frac=0.3, snv_only=False):
    """`sumstats_data.prepare_data_sumstats`, optionally training and validating on SNVs.

    The same three steps. Gene filters, pLoF anchors and the train/val split are computed
    on all variants, so genes, split and anchors are those of a run on all variants (the
    DeepRVAT model's); indel pLoFs still count towards beta1. With `snv_only` the indels
    are dropped only when the batches are built: the loss weights W_j and the validation
    metric are then over the gene's SNVs. CADD's pre-scored table has features for SNVs
    only, so this is where both objectives see the same variants.

    Returns ``(batch_dict, betas, standardize_dict, variant_df, scales)`` like
    `prepare_data_sumstats`; `variant_df` always holds all variants.
    """
    from deeprvat2_sumstats.sumstats_data import (
        load_sumstats_table,
        make_batches_sumstats,
        split_train_val_genes,
    )

    df, scales = load_sumstats_table(config, anno_cols)
    gene_dict = split_train_val_genes(df, config, seed_gene_val_frac)
    batch_df = df.filter(is_snv()) if snv_only else df
    batch_dict, betas, standardize_dict = make_batches_sumstats(
        batch_df, gene_dict, config, anno_cols
    )
    for split, genes in gene_dict.items():
        lost = set(genes) - set(batch_dict[split]["genes"])
        if lost:
            raise ValueError(
                f"{len(lost)} {split} genes have no SNVs, e.g. {sorted(lost)[:3]}: the "
                "split would no longer be the one of the all-variant run"
            )
    if snv_only:
        logger.info(
            "SNVs only: %d of %d rows, genes and split as for all variants",
            batch_df.height,
            df.height,
        )
    return batch_dict, betas, standardize_dict, df, scales


# --------------------------------------------------------------------------------------
# scoring arbitrary variants with linear models on CADD's features
# --------------------------------------------------------------------------------------


def extract_cadd_lines(cadd_parquet, variant_ids, output):
    """Stream every CADD line of `variant_ids` to `output` (one pass over the genome-wide
    table), keeping `chrom` and `pos` so `score_linear_cadd` can read it by region."""
    (
        cadd_lines_query(cadd_parquet, variant_ids)
        .drop("ref", "alt")
        .with_columns(pl.col("chrom").cast(pl.String), pl.col("pos").cast(pl.Int64))
        .sink_parquet(output, engine="streaming")
    )
    logger.info("Wrote the CADD lines of %d variants to %s", len(variant_ids), output)


def score_linear_cadd(keys, lines_parquet, weights, anno_cols, chunk_rows=200_000):
    """Scores of linear models on CADD's features for every (`id`, `region`) of `keys`.

    `weights` maps a model name to a weight vector over `anno_cols`, the columns of a
    CADD-scaled feature table (`build_cadd_feature_table(..., cadd_scaling=True)`).
    Features are rebuilt from the CADD lines exactly as for the training table -- the
    gene's own line, CADD's NA values, scaled by CADD's SDs -- and are never stored:
    each chunk is transformed, multiplied with the weights and dropped.

    Returns `keys` with one column per model; null for non-SNVs and for (id, region)
    without any CADD line, whose features would only be CADD's NA values.
    """
    names = list(weights)
    w_mat = np.stack([np.asarray(weights[n], dtype=np.float64) for n in names], axis=1)
    feature_cols = [a for a in anno_cols if a != f"{PREFIX}missing"]
    i_missing = [i for i, a in enumerate(anno_cols) if a == f"{PREFIX}missing"]
    w_feat = np.delete(w_mat, i_missing, axis=0)

    parts = keys.select("id", "region").unique().with_columns(
        _chrom=pl.col("id").str.split(":").list.get(0).str.strip_prefix("chr"),
        _pos=pl.col("id").str.split(":").list.get(1).cast(pl.Int64),
    )
    lines = pl.scan_parquet(lines_parquet)
    out = []
    for (chrom,), part in parts.sort("_chrom", "_pos", "id", "region").group_by(
        "_chrom", maintain_order=True
    ):
        chrom_lines = lines.filter(pl.col("chrom") == chrom).collect()
        for start in range(0, part.height, chunk_rows):
            chunk = part.slice(start, chunk_rows)
            lo, hi = chunk["_pos"].min(), chunk["_pos"].max()
            chosen = select_line_per_gene(
                chunk.select("id", "region"),
                chrom_lines.filter(pl.col("pos").is_between(lo, hi)).drop("chrom", "pos"),
            )
            feats = cadd_scale(transform_cadd_lines(chosen))
            x = feats.select(feature_cols).to_numpy().astype(np.float64)
            scores = x @ w_feat
            ok = (chosen["_has_line"] & chosen.select(is_snv()).to_series()).to_numpy()
            scores[~ok] = np.nan
            out.append(
                chosen.select("id", "region").with_columns(
                    pl.Series(n, scores[:, j]).fill_nan(None) for j, n in enumerate(names)
                )
            )
        logger.info("chr%s: scored %d (id, region)", chrom, part.height)
    return pl.concat(out)
