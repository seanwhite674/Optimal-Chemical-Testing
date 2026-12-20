"""Plotting conventions for the thesis. One import, one look.

Every figure in `thesis_figures.ipynb` pulls its colours, sizes and fonts from here, so
changing a convention is a one-line edit in this file rather than a sweep through the
notebook.

Three conventions are fixed here:

  FONT     Computer Modern, matching `ociamthesis`. That class loads no font package, so the
           thesis body text is genuine CM; matplotlib ships `cmr10` (the CM Roman text face)
           and `mathtext.fontset="cm"` covers the maths, so $\\rho_{i,t}$ in a panel title is
           the same glyph as $\\rho_{i,t}$ in the body. `cmr10` has no U+2212, hence
           `axes.unicode_minus = False`.

  SIZE     Figures are embedded at 100% -- no \\includegraphics scaling -- so the point sizes
           set here are the point sizes on the page. TEXTWIDTH is the class's \\textwidth.
           Base 9pt sits just under the 11pt (\\small) captions and the 12pt body.

           `savefig.bbox` is deliberately NOT "tight": tight trims the page down to the ink,
           which would land a nominally 6.0in figure on a 5.76in page, and `width=\\textwidth`
           would then silently scale it back up by 4% and shift every point size. Padding is
           handled by `fig.tight_layout()` inside the declared size instead, so the PDF page
           is exactly `size()` and \\includegraphics scales by 1.0 either way it is written.

  COLOUR   Okabe-Ito, the colourblind-safe eight. Models, assays and outcomes each get their
           own slots, and a slot never means two things: blue is the global model everywhere,
           never NAM1 in the next figure.
"""

import logging
import os
import matplotlib as mpl


# ==================================================================================================
# Page geometry -- from `\setlength{\textwidth}{6.0in}` in ociamthesis.cls
# ==================================================================================================
TEXTWIDTH = 6.0                     # inches


def size(frac=1.0, height=2.2):
    """Figure size as a fraction of the thesis text width. `height` is inches, set by eye."""
    return (frac * TEXTWIDTH, height)


# ==================================================================================================
# Okabe-Ito palette
# ==================================================================================================
OI = {
    "blue":       "#0072B2",
    "vermillion": "#D55E00",
    "green":      "#009E73",
    "sky":        "#56B4E9",
    "orange":     "#E69F00",
    "purple":     "#CC79A7",
    "yellow":     "#F0E442",
    "black":      "#000000",
}

GREY, GRID_GREY, FAINT = "0.45", "0.85", "0.6"


# ==================================================================================================
# Models
# --------------------------------------------------------------------------------------------------
# The three runs name the same three models differently: the read-across run calls them
# scalar / per_test / rho_it_seq_ct, the Bellman and NAM-only runs call them rho / rho_t / rho_it.
# `canon` maps either naming onto the canonical key so one colour dict serves all three runs.
# ==================================================================================================
MODEL_KEYS = ("rho", "rho_t", "rho_it")

ALIAS = {"scalar": "rho",   "per_test": "rho_t", "rho_it_seq_ct": "rho_it",
         "rho":    "rho",   "rho_t":    "rho_t", "rho_it":        "rho_it"}


def canon(model):
    """Canonical model key, from whichever name the run used."""
    return ALIAS[model]


MODEL_TEX   = {"rho": r"$\rho$", "rho_t": r"$\rho_t$", "rho_it": r"$\rho_{i,t}$"}
MODEL_NAME  = {"rho": "Global",  "rho_t": "NAM-level", "rho_it": "Local"}
MODEL_COLOR = {"rho": OI["blue"], "rho_t": OI["vermillion"], "rho_it": OI["green"]}
MODEL_LS    = {"rho": "--", "rho_t": "-.", "rho_it": "-"}      # redundant cue alongside colour
MODEL_MK    = {"rho": "o",  "rho_t": "^",  "rho_it": "s"}


# ==================================================================================================
# Assays and outcomes
# --------------------------------------------------------------------------------------------------
# The assays deliberately take a DIFFERENT trio of slots from the models. They never share a
# figure, but they do share a thesis, and a reader who has learnt "blue = rho" should not meet
# blue again meaning NAM1.
#
# FP and FN share one colour: both are the model being wrong, and the marker (up / down) says
# which way it erred. That was the original figures' choice and it is the right one -- hue
# should encode right-vs-wrong, not the direction of the mistake.
# ==================================================================================================
# NAM4 appears only in the synthetic four-assay section. Green is the last Okabe-Ito hue that is
# not already carrying a meaning in an assay-coloured figure; it is also a model colour, but the
# two never share a figure -- assay hues appear in the IG panels, model hues everywhere else.
ASSAY_COLOR = {"NAM1": OI["orange"], "NAM2": OI["purple"], "NAM3": OI["sky"],
               "NAM4": OI["green"]}
ASSAY_MK    = {"NAM1": "o", "NAM2": "^", "NAM3": "s", "NAM4": "D"}

OUTCOME_COLOR = {"correct": OI["blue"], "FP": OI["vermillion"], "FN": OI["vermillion"]}
OUTCOME_MK    = {"correct": "o", "FP": "^", "FN": "v"}
OUTCOME_LABEL = {"correct": "Hit", "FP": "FP", "FN": "FN"}

# Animal/human concordance, for the cross-endpoint figure. This DELIBERATELY reuses the OUTCOME
# slots, because the axis it encodes is the same operational one: blue is the case that needs
# nothing, vermillion is the case flagged for follow-up. What is being flagged differs -- there a
# wrong call, here a chemical whose LLNA and human results part -- but a reader who has learnt
# "vermillion = look at this one" reads both figures correctly. The marker keeps them apart: FP/FN
# are triangles, discordance is a diamond.
CONCORD_COLOR = {"concordant": OI["blue"], "discordant": OI["vermillion"]}
CONCORD_MK    = {"concordant": "o", "discordant": "D"}
CONCORD_LABEL = {"concordant": "Concordant", "discordant": "Discordant"}


# An analogue's OWN recorded assay result y_{i,t}, for the analogue-by-analogue figure. The eight
# Okabe-Ito slots are already spoken for -- three models, three assays, two outcomes -- and reusing
# one here would break the rule above, so this pair sits deliberately outside the palette. It is
# the pair validated in `transfer_ladder_comparison.ipynb`: CVD dE 22.7, contrast >= 3:1 on white.
RESULT_COLOR = {0: "#4a3aa7", 1: "#e34948"}
RESULT_MK    = {0: "o", 1: "o"}


# ==================================================================================================
# rcParams
# ==================================================================================================
def use_style():
    """Apply the thesis look. Call once, at the top of the notebook."""
    mpl.rcParams.update({
        # --- font: Computer Modern, matching the 12pt ociamthesis body --------------------------
        "font.family":        "serif",
        "font.serif":         ["cmr10", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset":   "cm",
        "axes.unicode_minus": False,      # cmr10 has no U+2212; use ASCII hyphen
        "axes.formatter.use_mathtext": True,

        # --- sizes: figures embed at 100%, so these are points on the page ----------------------
        "font.size":       9,
        "axes.labelsize":  10,
        "axes.titlesize":  11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,

        # --- ink --------------------------------------------------------------------------------
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    0.8,
        "axes.axisbelow":    True,
        "grid.color":        GRID_GREY,
        "grid.linewidth":    0.6,
        "lines.linewidth":   1.6,
        "legend.frameon":    False,
        "xtick.direction":   "out",
        "ytick.direction":   "out",

        # --- output: PDF, embedded TrueType so the text stays selectable ------------------------
        "figure.dpi":      120,           # on-screen only
        "savefig.format":  "pdf",
        "savefig.bbox":    None,          # see the SIZE note in the module docstring
        "pdf.fonttype":    42,
        "pdf.compression": 6,
    })

    # fontTools reports the 1970-ish creation date baked into matplotlib's bundled cmr10 once
    # per subsetted font per save. Nothing is wrong and there is nothing to fix in the font, so
    # keep it out of every figure cell's output.
    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)


# ==================================================================================================
# Saving
# ==================================================================================================
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Thesis_Figs")


def save(fig, name):
    """Write `fig` to Thesis_Figs/<name>.pdf and return the path."""
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name + ".pdf")
    fig.savefig(path)
    return path
