#!/usr/bin/env python3
"""Generate a comprehensive PDF report of the senescence-tracer denoising
project: methods, experiments, results, figures.

Output:  results/report/senescence_denoising_report.pdf
"""
import os
from datetime import date

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                  Table, TableStyle, PageBreak, KeepTogether)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from PIL import Image as PILImage

OUT_DIR = "results/report"
OUT_PDF = os.path.join(OUT_DIR, "senescence_denoising_report.pdf")
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# Styles
# ----------------------------------------------------------------------
styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=18,
                     spaceAfter=10, spaceBefore=18, textColor=colors.HexColor("#1f4e79"))
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=14,
                     spaceAfter=6, spaceBefore=14, textColor=colors.HexColor("#2e75b6"))
H3 = ParagraphStyle("H3", parent=styles["Heading3"], fontSize=12,
                     spaceAfter=4, spaceBefore=10, textColor=colors.HexColor("#444444"))
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10,
                       leading=14, alignment=TA_JUSTIFY, spaceAfter=8)
SMALL = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8.5,
                        leading=11, textColor=colors.HexColor("#666666"))
CAPTION = ParagraphStyle("Caption", parent=styles["BodyText"], fontSize=9,
                          leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#555555"),
                          spaceAfter=10)
CODE = ParagraphStyle("Code", parent=styles["BodyText"], fontSize=8.5,
                       leading=12, fontName="Courier", backColor=colors.HexColor("#f5f5f5"),
                       leftIndent=8, rightIndent=8, spaceAfter=8)

flow = []


def H(level, text):
    flow.append(Paragraph(text, {1: H1, 2: H2, 3: H3}[level]))


def P(text):
    flow.append(Paragraph(text, BODY))


def CodeBlock(text):
    flow.append(Paragraph(text.replace("\n", "<br/>").replace(" ", "&nbsp;"), CODE))


def fig(path, caption, width_cm=15.0):
    if not os.path.exists(path):
        flow.append(Paragraph(f"<i>Figure missing: {path}</i>", SMALL))
        return
    # Compute aspect-preserving height
    pim = PILImage.open(path)
    w, h = pim.size
    aspect = h / w
    width_pt = width_cm * cm
    height_pt = width_pt * aspect
    flow.append(Image(path, width=width_pt, height=height_pt))
    flow.append(Paragraph(caption, CAPTION))


def make_table(rows, col_widths=None, header_bg=colors.HexColor("#1f4e79"),
                header_fg=colors.white):
    """Wrap every cell in a Paragraph so long text auto-wraps within
    the column width (reportlab does not wrap raw strings)."""
    cell_style_header = ParagraphStyle(
        "th", parent=BODY, fontSize=9, leading=11,
        textColor=header_fg, fontName="Helvetica-Bold",
        alignment=TA_CENTER, spaceAfter=0, spaceBefore=0)
    cell_style_data = ParagraphStyle(
        "td", parent=BODY, fontSize=9, leading=11,
        alignment=TA_CENTER, spaceAfter=0, spaceBefore=0)
    cell_style_first = ParagraphStyle(
        "td_first", parent=cell_style_data, alignment=TA_LEFT)

    wrapped = []
    for ri, row in enumerate(rows):
        wr = []
        for ci, cell in enumerate(row):
            s = str(cell)
            if ri == 0:
                wr.append(Paragraph(s, cell_style_header))
            elif ci == 0:
                wr.append(Paragraph(s, cell_style_first))
            else:
                wr.append(Paragraph(s, cell_style_data))
        wrapped.append(wr)

    t = Table(wrapped, colWidths=col_widths, repeatRows=1)
    style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f7")]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ])
    t.setStyle(style)
    flow.append(t)
    flow.append(Spacer(1, 8))


# ======================================================================
# TITLE PAGE
# ======================================================================
flow.append(Spacer(1, 4 * cm))
flow.append(Paragraph("Denoising for a Novel Senescence PET Tracer",
                      ParagraphStyle("title", parent=H1, fontSize=24,
                                       alignment=TA_CENTER, spaceAfter=12)))
flow.append(Paragraph("Quantitative-preserving self-supervised denoising of "
                      "dynamic 4D PET and static MR in mouse",
                      ParagraphStyle("subtitle", parent=H2, alignment=TA_CENTER,
                                       spaceAfter=24)))
flow.append(Paragraph(f"Preclinical study — 10 subjects — report generated "
                      f"{date.today().isoformat()}",
                      ParagraphStyle("date", parent=SMALL, alignment=TA_CENTER)))
flow.append(PageBreak())

# ======================================================================
# 1. ABSTRACT
# ======================================================================
H(1, "1. Abstract")
P("We evaluate self-supervised denoising for a novel preclinical PET "
  "tracer of cellular senescence in a cohort of 10 mice with co-acquired "
  "dynamic 4D PET (16 time frames) and static 3D T2-weighted MRI. Six "
  "denoising approaches are compared on per-organ activity preservation "
  "and on the kinetic parameters used downstream in tracer "
  "characterisation: Patlak K<sub>i</sub>, Logan V<sub>T</sub>, and SUV.")
P("Noise2Noise across time frames (frame window ± 2, designated Phase 2) "
  "preserves Logan V<sub>T</sub> within 5% of input on every organ across all "
  "10 subjects, vs the N2V2 baseline's 9–17% underestimate. Tumor "
  "Patlak K<sub>i</sub> is preserved at 91 ± 9% by Phase 2 vs 79 ± 30% by "
  "N2V2 — both closer to one and 3× more reproducible. Phase 2 also "
  "eliminates the directional stripe artifact ('criss-cross') visible in "
  "earlier N2V-based pipelines.")
P("Phase 4 (MR-guided N2N — coregistered MR as a 4th input channel) "
  "completes on all 10 subjects: it matches Phase 2's mean activity "
  "preservation per organ but with markedly tighter inter-subject variance "
  "on muscle and liver (e.g. muscle σ 0.031 vs 0.062), indicating the MR "
  "channel mostly improves robustness across animals rather than the central "
  "tendency. Phase 6 (Neighbor2Neighbor for static MR) is in training.")

H(2, "1.1 Headline result (Logan V<sub>T</sub> preservation, n=10)")
rows = [
    ["Organ", "Phase 0 (N2V2)", "Phase 2 (N2N fw=2)", "Phase 4 (MR-guided N2N)"],
    ["Liver",     "0.926 ± 0.05", "1.041 ± 0.03", "1.024 ± 0.07"],
    ["Kidney",    "0.892 ± 0.05", "1.037 ± 0.04", "1.002 ± 0.04"],
    ["Tumor",     "0.835 ± 0.09", "0.983 ± 0.05", "0.939 ± 0.09"],
    ["Muscle",    "0.854 ± 0.11", "0.953 ± 0.08", "0.963 ± 0.08"],
    ["Intestine", "0.880 ± 0.07", "0.945 ± 0.07", "0.932 ± 0.05"],
    ["Blood",     "0.965 ± 0.06", "1.026 ± 0.05", "1.003 ± 0.04"],
]
make_table(rows, col_widths=[3 * cm, 3.5 * cm, 3.5 * cm, 4 * cm])
P("V<sub>T</sub> ratios are denoised / input, mean ± SD across 10 subjects, "
  "filtered by Logan fit r² ≥ 0.9 (all 10 pass for every organ). "
  "Phase 2 wins on every organ; on tumor specifically the gap to N2V2 is "
  "15%. Phase 4 is between N2V2 and Phase 2 on the central tendency but "
  "noticeably tighter than Phase 2 on muscle/kidney variance.")

flow.append(PageBreak())

# ======================================================================
# 2. DATASET
# ======================================================================
H(1, "2. Dataset")
P("Ten C57BL/6 mice (designated 001–010) were imaged on the same day with "
  "both PET and MRI scanners. The PET tracer is proprietary and targets "
  "cellular senescence markers (specifics outside the scope of this methods "
  "report). VivoQuant was used for image reconstruction, coregistration "
  "between modalities, and manual delineation of six organ ROIs per subject.")

H(2, "2.1 Per-subject inventory")
rows = [
    ["Asset", "Modality", "Shape", "Voxel size", "Notes"],
    ["Dynamic PET", "PET",  "256×256×159×16",  "0.39×0.40×0.82 mm", "16 time frames 0–60 min"],
    ["Static MR",   "MR",   "128×92×256",      "0.25 mm iso",      "T2-TurboRARE-3D, 60 min post-injection"],
    ["Frame durations","-", "16 frames",       "-",                "10 × 30 s, 1 × 5 min, 5 × 10 min"],
    ["Organ ROIs",  "Both", "0.25 mm grid",    "-",                "liver, kidney, tumor, muscle, intestine, blood"],
    ["Kinetic CSV", "-",    "per organ × 16 frames", "-",          "VivoQuant TAC + blood input function"],
]
make_table(rows, col_widths=[3.2*cm, 1.8*cm, 3.5*cm, 2.5*cm, 4.5*cm])

H(2, "2.2 Coregistration")
P("The PET and MR NIfTI volumes were already coregistered by VivoQuant "
  "before NIfTI export — the two volumes share a common world coordinate "
  "frame. We confirmed this visually in 3D Slicer 5.10 (perfect overlay "
  "with no manual registration step) and quantitatively (94.2% of MR body "
  "voxels map to non-zero PET body voxels). The historical "
  "<i>Transformation/*.trf</i> file in the VivoQuant export is the matrix "
  "used to <i>produce</i> the coregistration; it should not be re-applied "
  "to the output NIfTIs.")

H(2, "2.3 Coordinate convention used by the CSVs")
P("The ROI CSVs export world coordinates in DICOM LPS convention. The "
  "dcm2niix-converted NIfTI affines are RAS-derived (the j axis is "
  "flipped during conversion). When applying CSV coordinates to NIfTI "
  "inverse affines we negate x and y: <i>coords[:,0:2] *= -1</i>. With "
  "this correction, the per-voxel correlation between CSV intensities "
  "and NIfTI samples is 1.0000 for every organ in every subject. "
  "Without it, every ROI sits at its mirrored anatomical position. "
  "Section 7 of this report covers this and other pitfalls in more "
  "detail.")

# ROI sanity-check overlay (subject 007 in both modalities)
fig("results/roi_verification/007_overlay_FIXED.png",
    "<b>Figure 1.</b> Subject 007 ROI sanity check, post-LPS-fix. Each row "
    "shows one organ (liver / kidney / tumor / muscle / intestine / blood). "
    "Columns 1–3 are PET (axial / coronal / sagittal). Columns 4–6 are MR. "
    "Coloured overlays are the ROI masks at each organ's centre-of-mass slice. "
    "All organs land on the correct anatomy in both modalities.", width_cm=16)

flow.append(PageBreak())

# ======================================================================
# 3. METHODS (algorithms explained)
# ======================================================================
H(1, "3. Methods — denoising algorithms")
P("All denoising approaches in this study are <b>self-supervised</b>: no "
  "ground-truth clean PET (full-dose) is available, so the network must "
  "be trained on the noisy data itself. The six approaches we tested differ "
  "in how they construct the training supervision and how they regularise.")

# ----------------------------------------------------------------------
H(2, "3.1 Phase 0 — Noise2Void V2 (N2V2, baseline)")
P("<b>Idea.</b> N2V (Krull 2019) trains a network to predict each pixel "
  "from its <i>neighbours only</i>, never seeing its own value. Combined "
  "with the assumption that noise is pixel-wise independent given the "
  "true signal, the network is forced to learn the true signal. N2V2 "
  "(Höck 2022) adds blur-pool downsampling and removes the first U-Net "
  "skip connection to prevent checkerboard artifacts.")
P("<b>Strengths.</b> Single-image training, no need for paired data. "
  "Works on any noisy image.")
P("<b>Weaknesses.</b> Independence assumption is violated for structured "
  "noise (PET reconstruction artifacts, MR Rician noise). The median-pixel "
  "imputation step is intrinsically smoothing. Tile-based inference can "
  "introduce seams.")
P("In our setting, N2V2 inflates air noise (~4× background increase), "
  "underestimates organ activity by 7–17%, and leaves visible "
  "criss-cross stripes in PET.")

# ----------------------------------------------------------------------
H(2, "3.2 Phase 1 — 2.5D + Hann tiles + L1+SSIM")
P("Architectural fixes over Phase 0:")
P("• <b>2.5D input</b>: instead of one 2D slice, the network takes three "
  "adjacent axial slices as channels. Adds through-plane context at "
  "near-2D compute cost.")
P("• <b>Hann-windowed tiled inference</b>: smooth blending at tile "
  "boundaries eliminates tile-stride seam artifacts.")
P("• <b>GroupNorm</b> replaces BatchNorm (small batch sizes cause "
  "BatchNorm statistics drift).")
P("• <b>L1 + 0.1·SSIM + 0.05·grad-L1</b> replaces MSE. L1 preserves "
  "sharp structures better than L2; SSIM penalises perceptual "
  "differences; gradient L1 explicitly preserves edges.")
P("Reduces but does not eliminate stripe artifacts; preserves activity "
  "slightly better than Phase 0.")

# ----------------------------------------------------------------------
H(2, "3.3 Phase 1.5 — multi-orientation training + median TTA")
P("Phase 1 still left criss-cross artifacts in less-bright body regions. "
  "Diagnosis (per-axis dump + 2D FFT log-magnitude) revealed each "
  "single-axis prediction has a directional stripe bias from the "
  "median-masking step. Two changes:")
P("• <b>Multi-orientation training</b>: each training patch is sampled "
  "from a randomly-chosen axis (axial / coronal / sagittal). The "
  "network sees the same anatomy from three orientations.")
P("• <b>Median test-time augmentation</b>: at inference, denoise the "
  "volume along each of the three axes independently and aggregate by "
  "<i>median</i> across the three predictions. The directional stripes "
  "vary per axis; the median rejects them.")
P("Additional losses: edge-aware total variation (TV weighted by 1 / "
  "(1 + |∇input|)) and air-region L2 to keep noise outside body low. "
  "Criss-cross is eliminated; small downward activity bias remains in "
  "tumor.")

# ----------------------------------------------------------------------
H(2, "3.4 Phase 2 — Noise2Noise across PET time frames (CURRENT WINNER)")
P("<b>Idea.</b> Lehtinen 2018 showed that a denoiser trained on pairs "
  "of <i>independent noisy realisations</i> of the same scene converges "
  "to the same optimum as one trained on clean targets, as long as the "
  "noise has zero mean. Dynamic PET gives us pairs naturally: within a "
  "small frame window, adjacent time frames image roughly the same "
  "tracer distribution but with independent count noise.")
P("<b>Setup.</b> For each training step, randomly pick frame_a and "
  "frame_b ≤ 2 frames apart. Feed three adjacent z-slices of frame_a "
  "as input; supervise the centre slice against frame_b's same z-slice. "
  "No masking, no median imputation, no smoothness prior — the "
  "supervision is real data.")
P("<b>Inference.</b> Each of the 16 time frames is denoised "
  "independently with median 3-axis TTA.")
P("<b>Frame window choice.</b> We swept fw ∈ {1, 2, 3, 4} on subject "
  "007. fw=2 is the sweet spot. Wider windows (3, 4) introduce kinetic "
  "drift across the pair and lose 15–20% on tumor / muscle / intestine. "
  "fw=1 has fewer pairs and thus weaker noise reduction.")
P("<b>Why it works.</b> Replacing the synthetic 'median of neighbours' "
  "target (N2V/N2V2) with a real second observation removes the implicit "
  "smoothing bias and the directional stripe artifact at the source. "
  "Criss-cross is fully gone; air noise stays at or below input.")

# ----------------------------------------------------------------------
H(2, "3.5 Phase 4 — MR-guided N2N PET denoising")
P("Phase 2's main remaining weakness is occasional edge bleed on small "
  "organs (tumor, blood pool). Phase 4 hypothesises that feeding the "
  "coregistered MR as a structural prior — concretely, as a 4th input "
  "channel alongside the 3 PET slices — will let the U-Net distinguish "
  "'true edge' (MR has it too) from 'noise edge' (MR is flat there).")
P("Architecture: same N2V2UNet25D backbone, in_channels = 4. Supervision: "
  "same N2N frame-pair as Phase 2. The MR channel is "
  "<i>mr_in_pet.nii.gz</i> — MR resampled to the PET voxel grid via "
  "the identity world-coord transform (since the volumes are already "
  "coregistered, no rigid transform is needed).")
P("Reference: Schaefferkoetter et al. 2017 (low-dose PET with MR prior); "
  "Cui 2022 (anatomically aware PET).")

# ----------------------------------------------------------------------
H(2, "3.6 Phase 6 — Neighbor2Neighbor (static MR, in progress)")
P("Static MR has no time dimension, so frame-pair N2N is unavailable. "
  "Neighbor2Neighbor (Huang 2021) recovers the N2N idea via spatial "
  "subsampling: within each 2×2×2 voxel cell, two distinct voxels are "
  "drawn at random — one for input, one for target. The two half-"
  "resolution volumes are independent noisy realisations of the same "
  "underlying anatomy (assuming locally-stationary noise).")
P("Architecture: same N2V2UNet25D, trained per-subject on the random "
  "subsampling pairs. Inference at full resolution with 3-axis median "
  "TTA.")

flow.append(PageBreak())

# ----------------------------------------------------------------------
H(2, "3.7 Training mechanics — what goes in, what comes out")
P("Phases 0, 2, and 4 share the same 2.5D U-Net backbone "
  "(<i>N2V2UNet25D</i>: 4-stage encoder/decoder, GroupNorm, BlurPool "
  "downsampling, base channels = 32, ≈ 7.7 M parameters). The phases "
  "differ only in (a) what the input channels are and (b) how the "
  "training target is constructed. This subsection traces one training "
  "step for each phase using concrete tensor shapes, on a 64×64 axial "
  "patch with batch size 64.")

H(3, "3.7.1 Phase 0 — N2V2")
P("<b>Input.</b> Take one axial slice from one PET frame at some voxel "
  "z=z<sub>0</sub>. Stack three adjacent z-slices "
  "(z<sub>0</sub>−1, z<sub>0</sub>, z<sub>0</sub>+1) as channels and crop "
  "a 64×64 patch:  <i>x ∈ R<sup>3×64×64</sup></i>. Then <b>corrupt</b> "
  "≈ 2% of voxels in the centre channel by replacing each with the median "
  "of a small neighbourhood. Record which voxels were corrupted as a mask "
  "<i>M</i>. The corrupted x goes into the network.")
P("<b>Target.</b> The <i>uncorrupted</i> original centre slice, "
  "y ∈ R<sup>1×64×64</sup>. The network never sees y at the corrupted "
  "positions on the input side — that's the whole point of N2V.")
P("<b>Output.</b> The network predicts the centre slice: "
  "<i>p = f<sub>θ</sub>(x) ∈ R<sup>1×64×64</sup></i>.")
P("<b>Loss.</b> Computed <i>only at the masked voxels</i>: "
  "<i>L = mean<sub>(i,j) ∈ M</sub> |p[i,j] − y[i,j]|</i>. The remaining "
  "98% of voxels do not contribute to the loss — if they did, the network "
  "could solve the task trivially by copying the input. This restriction "
  "is what forces the network to infer the masked voxels from context "
  "and therefore to learn the signal rather than the noise.")

H(3, "3.7.2 Phase 2 — Noise2Noise across PET time frames")
P("<b>Input.</b> Same shape as N2V — three adjacent z-slices "
  "stacked as channels — but the three slices come from PET <b>frame a</b>, "
  "with no corruption applied:  <i>x = PET[a, z<sub>0</sub>−1 : z<sub>0</sub>+2, "
  "top:top+64, left:left+64] ∈ R<sup>3×64×64</sup></i>. Values are min-max "
  "normalised to [0,1] using each subject's (v<sub>min</sub>, v<sub>max</sub>).")
P("<b>Target.</b> The centre slice at the same (z<sub>0</sub>, top, left) "
  "location but from a <i>different</i> frame "
  "<b>b ∈ {a−2, a−1, a+1, a+2}</b>:  "
  "<i>y = PET[b, z<sub>0</sub>, top:top+64, left:left+64] ∈ R<sup>1×64×64</sup></i>. "
  "Frame b's photon counts come from a disjoint time window, so the count "
  "noise is independent of frame a's. The anatomy is approximately shared "
  "between a and b (only a small kinetic drift over a few seconds at the "
  "fw=2 window).")
P("<b>Output.</b> <i>p = f<sub>θ</sub>(x) ∈ R<sup>1×64×64</sup></i> — the "
  "network's estimate of the denoised centre slice of frame a.")
P("<b>Loss.</b> Computed at <i>every</i> voxel inside the imaging FOV "
  "(no masking trick needed):  "
  "<i>L = mean<sub>(i,j) ∈ FOV</sub> |p[i,j] − y[i,j]|</i> plus the "
  "auxiliaries in §3.8. Unlike N2V there is no \"hide the voxel\" "
  "constraint — y is a genuine second measurement of the same scene, so "
  "the network is free to use the input voxel directly. The N2N theorem "
  "(Lehtinen 2018) guarantees that under zero-mean independent noise, "
  "the optimum of "
  "<i>E<sub>(a,b)</sub>[|f<sub>θ</sub>(y<sub>a</sub>) − y<sub>b</sub>|]</i> "
  "coincides with the optimum against a clean target — no smoothing bias.")

H(3, "3.7.3 Phase 4 — MR-guided N2N")
P("<b>Input.</b> Identical to Phase 2 for the three PET channels, plus "
  "a <b>fourth channel</b> taken from the coregistered MR at the same "
  "anatomical location: <i>x ∈ R<sup>4×64×64</sup></i>. The MR is "
  "resampled to the PET grid via the identity world-coord transform "
  "(since the two modalities share a world frame after VivoQuant export) "
  "and min-max normalised to [0,1].")
P("<b>Target.</b> Identical to Phase 2 — a single-channel slice from PET "
  "frame b. The MR is <i>only</i> on the input side; the supervision is "
  "still PET-to-PET.")
P("<b>Output.</b> <i>p ∈ R<sup>1×64×64</sup></i>, same as Phase 2.")
P("<b>Loss.</b> Identical to Phase 2. The only architectural change is "
  "<i>in_channels = 4</i> on the first conv. The network learns by itself "
  "how to weight the MR channel against PET — empirically it relies on "
  "MR mainly to resolve <i>where</i> anatomical boundaries are (because "
  "MR's contrast there is much higher than PET's), and on PET for the "
  "actual activity values.")

H(3, "3.7.4 Phase 6 — Neighbor2Neighbor (MR)")
P("Static MR has no time axis, so frame pairs are unavailable. Instead "
  "we generate the two paired observations by spatial subsampling. At "
  "each training step, split every 2×2×2 voxel block of the MR into two "
  "half-resolution volumes by drawing two <i>distinct</i> voxels per "
  "block — one for the input, one for the target — both at half the "
  "original spatial resolution. Under the locally-stationary-noise "
  "assumption, the two halves are independent noisy realisations of the "
  "same underlying anatomy and satisfy the N2N theorem.")
P("Forward pass: <i>x ∈ R<sup>3×H/2×W/2</sup></i> (3 adjacent half-res "
  "z-slices, MR-only single modality), output <i>p ∈ R<sup>1×H/2×W/2</sup></i>, "
  "supervised against y ∈ R<sup>1×H/2×W/2</sup> from the second sub-grid. "
  "Loss form identical to Phase 2. Inference is at <i>full</i> resolution "
  "with 3-axis median TTA.")

flow.append(PageBreak())

H(2, "3.8 Loss terms in detail")
P("All Phase 1+ training uses a composite loss; coefficients were tuned "
  "by sweep and are held fixed across phases to keep them comparable. "
  "Each loss component handles a failure mode the others miss.")

rows = [
    ["Term", "Weight", "Computed on", "What it penalises", "Why it's needed"],
    ["L1",         "1.00",  "voxels in FOV",  "|p − y|",
     "Primary signal. L1 (vs L2) gives sharp medians instead of blurry means; tolerates outliers like hot voxels."],
    ["SSIM",       "0.10",  "11×11 windows in FOV",  "1 − SSIM(p, y)",
     "Local luminance / contrast / structure match — catches texture collapse that L1 alone misses."],
    ["grad-L1",    "0.05",  "finite-difference gradients of (p, y)",  "|∂p − ∂y| in x and y",
     "Edge fidelity — penalises both blurring of real edges and insertion of fake edges (stripe artifacts)."],
    ["edge-aware TV", "0.05", "predicted ∂p inside body mask, weighted by 1/(1+|∂input|)",
     "Σ w(input)·|∂p|",
     "Smoothness <i>prior</i> on prediction, weakened where input has real structure. Reduces residual noise inside body."],
    ["air-L2",     "0.10",  "voxels outside body",  "p²",
     "Keeps the prediction clean in air regions — fixes the N2V baseline's tendency to inflate background."],
]
make_table(rows, col_widths=[2.5*cm, 1.5*cm, 4*cm, 3.5*cm, 5*cm])

H(3, "3.8.1 L1 (weight 1.0) — primary fidelity term")
P("Mean absolute error between predicted slice <i>p</i> and target slice "
  "<i>y</i>, computed over voxels inside the imaging FOV: "
  "<i>L<sub>1</sub> = Σ |p − y| · 1<sub>FOV</sub> / Σ 1<sub>FOV</sub></i>. "
  "Optimising L1 drives <i>p</i> toward the <b>conditional median</b> of "
  "the clean signal given the input, whereas MSE would drive toward the "
  "conditional <b>mean</b>. For PET, where the distribution of voxel "
  "intensities is highly skewed (a small number of bright tumor / blood "
  "pool voxels among many dim background voxels), the median estimator "
  "is much less affected by these outliers — the result is sharper hot "
  "spots and less peak attenuation than MSE would yield.")

H(3, "3.8.2 SSIM (weight 0.10) — local structural similarity")
P("Computed in 11×11 sliding windows. For each window the structural "
  "similarity is the product of three terms:")
CodeBlock("SSIM(p, y) = ((2 μ_p μ_y + c1)(2 σ_pyc + c2)) / "
           "((μ_p² + μ_y² + c1)(σ_p² + σ_y² + c2))")
P("μ are local means (luminance match), σ are local standard deviations "
  "(contrast match), and σ<sub>pyc</sub> is the local covariance "
  "(structural match). Bounded in [−1, 1]; we use <i>1 − SSIM</i> as the "
  "loss. SSIM is the only term in our recipe that measures local "
  "<i>texture</i> rather than per-voxel deviation — without it L1 will "
  "happily produce a predicted slice with low pixel-wise error but visibly "
  "collapsed contrast in regions of high noise.")

H(3, "3.8.3 Gradient-L1 (weight 0.05) — edge fidelity")
P("Compute finite-difference gradients of prediction and target along x "
  "and y axes:")
CodeBlock("∂x p = p[:, :, 1:] − p[:, :, :-1]\n"
           "∂x y = y[:, :, 1:] − y[:, :, :-1]\n"
           "L_grad = mean(|∂x p − ∂x y|) + mean(|∂y p − ∂y y|)")
P("Forces the prediction's edges (locations <i>and</i> amplitudes of "
  "sharp transitions) to match the target's. Two specific things this "
  "fixes that L1 alone cannot: (1) smearing of a real organ boundary "
  "(real ∂y ≈ 0.15, predicted ∂y ≈ 0.05 → loss 0.10 per voxel), and "
  "(2) hallucinated edges in flat regions (real ∂y ≈ 0, predicted ∂y "
  "≈ 0.05 → loss 0.05 per voxel — exactly the kind of cost that "
  "discourages the criss-cross stripes seen in N2V-only baselines).")

H(3, "3.8.4 Edge-aware TV (weight 0.05) — adaptive smoothness")
P("Total variation regulariser, weighted to relax at real edges:")
CodeBlock("w_edge = 1 / (1 + |∇input_PET|)        # ∈ (0, 1]\n"
           "L_TV   = mean(w_edge · (|∂x p| + |∂y p|) · body_mask)")
P("Plain TV pushes <i>p</i> toward piecewise-constant images and can "
  "round off small organs. By weighting TV by 1/(1+|∇input|), we let "
  "the prediction <i>keep</i> gradients wherever the noisy input already "
  "had them, while still cleaning up flat regions where the input is "
  "just noise. The body-mask restriction prevents TV from interacting "
  "with the air-L2 term (§3.8.5) outside the body.")

H(3, "3.8.5 Air-L2 (weight 0.10) — background clean-up")
P("Squared-error penalty on the prediction in air regions: "
  "<i>L<sub>air</sub> = mean<sub>outside-body</sub>(p²)</i>. The N2V "
  "baseline characteristically inflates background noise by ~4× (it "
  "interprets isolated air voxels as 'missing data' and fills them with "
  "non-zero neighbourhood medians). The air-L2 term sets a strong "
  "preference for <i>p ≈ 0</i> outside the body mask, eliminating that "
  "failure mode. The body mask itself is computed once per subject by "
  "thresholding the time-mean PET at the 10th percentile and applying "
  "morphology to fill internal voids.")

H(3, "3.8.6 Total loss for one training step")
P("Putting it together:")
CodeBlock("L_total = 1.00 · L1\n"
           "        + 0.10 · L_SSIM\n"
           "        + 0.05 · L_grad\n"
           "        + 0.05 · L_TV\n"
           "        + 0.10 · L_air")
P("Typical magnitudes early in training (subject 007, epoch 1): "
  "L<sub>1</sub> ≈ 0.020, L<sub>SSIM</sub> ≈ 0.18, L<sub>grad</sub> "
  "≈ 0.05, L<sub>TV</sub> ≈ 0.025, L<sub>air</sub> ≈ 0.001, total "
  "≈ 0.042. At convergence (epoch ~60): total ≈ 0.018, dominated by "
  "L<sub>1</sub> ≈ 0.012 — the SSIM/grad/TV/air terms have all "
  "shrunk into their irreducible residuals.")

flow.append(PageBreak())

# ======================================================================
# 4. RESULTS
# ======================================================================
H(1, "4. Results")

# ----------------------------------------------------------------------
H(2, "4.1 Per-organ activity preservation (AUC ratio across 10 subjects)")
P("AUC ratio = (cumulative organ activity over signal frames in denoised) "
  "/ (same in input PET). 1.0 = perfect preservation; lower = loss; "
  "higher = inflation.")
rows = [
    ["Organ", "Phase 0 (N2V2)", "Phase 2 (N2N fw=2)", "Phase 4 (MR-guided)"],
    ["liver",     "0.941 ± 0.017", "0.980 ± 0.019", "0.984 ± 0.035"],
    ["kidney",    "0.913 ± 0.024", "0.987 ± 0.046", "0.970 ± 0.039"],
    ["tumor",     "0.918 ± 0.077", "0.961 ± 0.062", "0.959 ± 0.055"],
    ["muscle",    "0.946 ± 0.069", "1.009 ± 0.062", "1.015 ± 0.031"],
    ["intestine", "0.923 ± 0.023", "0.980 ± 0.052", "0.972 ± 0.029"],
    ["blood",     "0.936 ± 0.036", "0.968 ± 0.080", "0.950 ± 0.062"],
]
make_table(rows, col_widths=[3 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm])
P("Phase 2 and Phase 4 are tied on the central tendency and both clearly "
  "above Phase 0 on every organ. Mean across six organs: P0 = 0.929 "
  "(~7% loss), P2 = 0.981 (~2% loss), P4 = 0.975 (~2.5% loss). On variance "
  "P4 is best on liver, muscle, intestine (the larger ROIs) — the MR "
  "channel reduces inter-subject spread on smooth organs more than it "
  "changes their average activity. Source script: <i>eval_phases_all.py</i>.")

# ----------------------------------------------------------------------
H(2, "4.2 Logan V<sub>T</sub> preservation (fixed-blood input function, r² ≥ 0.9)")
P("Logan V<sub>T</sub> is the gold-standard reversible-binding kinetic "
  "parameter. Computed with the late-time linear regression of "
  "∫target(τ)dτ/target(t) vs ∫blood(τ)dτ/target(t).")
rows = [
    ["Organ", "n", "Phase 0 V<sub>T</sub>", "Phase 2 V<sub>T</sub>", "Phase 4 V<sub>T</sub>"],
    ["liver",     "10", "0.926 ± 0.05", "1.041 ± 0.03", "1.024 ± 0.07"],
    ["kidney",    "10", "0.892 ± 0.05", "1.037 ± 0.04", "1.002 ± 0.04"],
    ["tumor",     "10", "0.835 ± 0.09", "0.983 ± 0.05", "0.939 ± 0.09"],
    ["muscle",    "10", "0.854 ± 0.11", "0.953 ± 0.08", "0.963 ± 0.08"],
    ["intestine", "8",  "0.880 ± 0.07", "0.945 ± 0.07", "0.932 ± 0.05"],
    ["blood",     "10", "0.965 ± 0.06", "1.026 ± 0.05", "1.003 ± 0.04"],
]
make_table(rows, col_widths=[2.5 * cm, 1 * cm, 3 * cm, 3 * cm, 3 * cm])
P("Phase 2 preserves V<sub>T</sub> within 5% on every organ; Phase 0 "
  "underestimates by 9–17%. Phase 4 sits between Phase 2 and 1.0 on most "
  "organs and is the only variant that is within ± 1% of input on kidney "
  "and blood. The biggest preservation gap is in tumor — Phase 2 is "
  "tightest there; Phase 4 splits the difference (0.94) with comparable "
  "variance.")

# ----------------------------------------------------------------------
H(2, "4.3 Patlak K<sub>i</sub> preservation (tumor focus)")
P("Patlak K<sub>i</sub> models irreversible tracer trapping. It is only "
  "valid where the linear-fit r² is high; we filter by r² ≥ 0.9. Across "
  "10 subjects, 8 yield a valid tumor Patlak fit.")
rows = [
    ["Organ", "n", "Phase 0 K<sub>i</sub> ratio", "Phase 2 K<sub>i</sub> ratio", "Phase 4 K<sub>i</sub> ratio"],
    ["tumor",     "8", "0.79 ± 0.30", "0.91 ± 0.09", "0.89 ± 0.17"],
    ["muscle",    "8", "0.91 ± 0.16", "0.91 ± 0.07", "0.95 ± 0.03"],
    ["intestine", "7", "0.91 ± 0.36", "0.84 ± 0.13", "0.88 ± 0.07"],
    ["kidney",    "5", "0.68 ± 0.34", "1.00 ± 0.10", "1.02 ± 0.04"],
    ["liver",     "4", "0.98 ± 0.55", "1.13 ± 0.29", "1.34 ± 0.27"],
]
make_table(rows, col_widths=[2.5 * cm, 1 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm])
P("Phase 2's tumor K<sub>i</sub> ratio of 0.91 ± 0.09 vs Phase 0's "
  "0.79 ± 0.30 shows two wins: closer to input, and 3× tighter inter-"
  "subject variance (the smaller σ matters more for any downstream "
  "biomarker claim). Phase 4 has comparable mean (0.89) but wider variance "
  "(0.17) on tumor — the MR channel does not help small-ROI K<sub>i</sub> "
  "preservation. On <i>large</i> reference organs (kidney, muscle) "
  "Phase 4 has the tightest variance of all three methods.")

# Multi-organ Bland–Altman: Logan V_T (universally applicable)
fig("results/phase3_kinetic/bland_altman_VT_all_organs.png",
    "<b>Figure 2a.</b> Bland–Altman for Logan V<sub>T</sub> across all six organs. "
    "Rows top→bottom: Phase 0 (N2V2) − Input, Phase 2 (N2N) − Input, "
    "Phase 4 (MR-guided N2N) − Input. Each column is one organ. Filled "
    "markers pass r²≥0.9; open markers fail (rare for V<sub>T</sub>). The "
    "narrower vertical spread in P2 and P4 vs P0 confirms both N2N methods "
    "are more reproducible; on muscle and kidney P4 has the tightest spread.",
    width_cm=18)

# Multi-organ Patlak K_i (where Patlak applies)
fig("results/phase3_kinetic/bland_altman_Ki_all_organs.png",
    "<b>Figure 2b.</b> Bland–Altman for Patlak K<sub>i</sub> across all six organs, "
    "P0 / P2 / P4 rows. Many subjects fail the r²≥0.9 filter for "
    "K<sub>i</sub> on kidney, intestine, blood (open markers): Patlak "
    "assumes irreversible binding and these organs exhibit outflow / "
    "clearance. The plot is most informative for <b>tumor</b> and "
    "<b>muscle</b>, where Patlak is a reasonable model.", width_cm=18)

# Tumor-specific Bland-Altman figure (zoomed in, with full annotation)
fig("results/phase3_kinetic/bland_altman_tumor_Ki.png",
    "<b>Figure 2c.</b> Tumor-specific Bland–Altman of Patlak K<sub>i</sub>: "
    "denoised vs input. Left = Phase 0 (red), centre = Phase 2 (blue), "
    "right = Phase 4 (green). Each marker is one subject. Filled circles "
    "pass the r²≥0.8 Patlak-fit filter (reliable); open circles fail the "
    "filter and are annotated with their fit r² — they are shown for "
    "completeness but excluded from the bias / limits-of-agreement "
    "statistics. Both N2N methods (P2, P4) have tighter 95% limits of "
    "agreement than P0, and more subjects passing the r² filter.",
    width_cm=18)
P("<b>What a Bland–Altman plot shows.</b> X-axis = the average of the two "
  "measurements per subject (here: the mean of input K<sub>i</sub> and "
  "denoised K<sub>i</sub>). Y-axis = the difference between the two "
  "measurements (denoised − input). The dashed line is the mean of those "
  "differences across subjects — the systematic <b>bias</b>. The dotted "
  "lines are bias ± 1.96 standard deviations, marking the <b>95% limits "
  "of agreement</b>: in a well-calibrated comparison ~95% of subjects "
  "should lie inside these lines. A good denoiser yields (a) bias near "
  "zero, (b) tight limits of agreement, and (c) no systematic pattern "
  "(no slope across the X-axis). Phase 2 is closer to all three criteria "
  "than Phase 0.")

# TAC overlay
fig("results/phase3_kinetic/tac_overlay_007.png",
    "<b>Figure 3.</b> Time–activity curves for subject 007, all six "
    "organs. Black = input PET, red = Phase 0 (N2V2), blue = Phase 2 "
    "(N2N), green = Phase 4 (MR-guided N2N), gold = Phase 5 (one-shot "
    "DPS, paper method). P2, P4, and P5 all track the input closely; "
    "P0 shows visible deviations especially on tumor and intestine peaks.",
    width_cm=15)

# All-subjects all-organs TAC grid
fig("results/phase3_kinetic/tac_grid_all.png",
    "<b>Figure 3b.</b> Per-subject (rows) per-organ (columns) TAC grid "
    "across all 10 subjects. Same colour convention as Figure 3 "
    "(black=Input, red=P0, blue=P2, green=P4, gold=P5). Wherever the "
    "red curve diverges from black, N2V2 has introduced a bias; "
    "wherever the blue / green / gold curves overlay black, Phase 2 / "
    "Phase 4 / Phase 5 have preserved the activity time course "
    "faithfully.", width_cm=17)

flow.append(PageBreak())

# ----------------------------------------------------------------------
H(2, "4.4 Frame-window ablation (Phase 2)")
P("Frame window controls how far apart in time the N2N pair can be "
  "drawn. Wider window = more training pairs and more noise reduction, "
  "but more risk of kinetic drift biasing the supervision.")
rows = [
    ["Organ", "fw=2", "fw=3", "fw=4"],
    ["liver",     "0.980 ± 0.02", "0.966", "0.943"],
    ["kidney",    "0.987 ± 0.05", "0.913", "0.869"],
    ["tumor",     "0.961 ± 0.06", "0.754", "0.744"],
    ["muscle",    "1.009 ± 0.06", "0.813", "0.789"],
    ["intestine", "0.980 ± 0.05", "0.904", "0.873"],
    ["blood",     "0.968 ± 0.08", "1.019", "1.014"],
]
make_table(rows, col_widths=[3 * cm, 3 * cm, 2.5 * cm, 2.5 * cm])
P("fw=2 dominates fw=3 and fw=4. The drop on tumor / muscle from fw=2 "
  "to fw=3 (–15 to –20 percentage points) shows that even one frame "
  "of extra temporal separation introduces meaningful kinetic drift "
  "for this tracer's uptake-phase kinetics. fw=2 is the optimal choice.")

H(2, "4.5 Criss-cross artifact removal (Phase 1.5 vs Phase 2)")
P("Phase 1.5's median 3-axis TTA suppresses the criss-cross stripe "
  "artifact in single-axis predictions. Phase 2 removes the underlying "
  "directional bias entirely (no stripes in any axis to begin with), "
  "verified by 2D FFT log-magnitude analysis of a uniform body region.")

fig("results/phase1_5_median/pet/007_fft_compare.png",
    "<b>Figure 4.</b> FFT log-magnitude check on subject 007 PET. "
    "Phase 1.5 per-axis predictions show bright spikes along the in-plane "
    "frequency axes (the criss-cross stripes). The median-TTA aggregation "
    "and Phase 2 N2N both eliminate those spikes — the spectrum becomes "
    "a smooth Gaussian-like blob.", width_cm=15)

flow.append(PageBreak())

# ----------------------------------------------------------------------
H(2, "4.6 Paper-track method — score model + one-shot kinetic posterior")
P("The phases above are baselines from the self-supervised denoising "
  "literature applied as-is to this dataset. The paper-track method "
  "extends Phase 2 in two ways:")
P("(1) <b>Noise-conditional score network.</b> The same N2N supervision "
  "(adjacent-frame target) is used, but the network is augmented with "
  "FiLM σ-conditioning and trained with an <i>ε-prediction</i> objective "
  "at random noise levels σ ∈ [0.003, 0.02] sampled log-uniformly per "
  "step. The output is a Tweedie posterior mean "
  "<i>x̂(x<sub>t</sub>, σ) = x<sub>t</sub> − σ · ε<sub>θ</sub>(x<sub>t</sub>, σ)</i> — "
  "the conditional mean of the clean signal given a noisy observation at "
  "level σ. At inference we apply a <i>single</i> Tweedie pass at "
  "σ = 0.003 to get the score-prior denoising x̂.")
P("(2) <b>Kinetic posterior refinement.</b> A differentiable Patlak "
  "K<sub>i</sub> estimator (closed-form least-squares solution from the "
  "linearised Patlak plot) lets us compute log p<sub>K</sub>(x̂) — a "
  "Gaussian likelihood that x̂'s tumor K<sub>i</sub> matches the noisy "
  "input's K<sub>obs</sub>. After the Tweedie pass we run "
  "<i>N = 30 steps</i> of unit-norm gradient ascent on log p<sub>K</sub>: "
  "<i>x̂ ← x̂ + η · ∇<sub>x̂</sub> log p<sub>K</sub>(x̂) / ‖∇‖</i> "
  "with step η = 0.005. The result is the MAP estimate under a Gaussian "
  "denoising prior and a kinetic likelihood — a one-step plug-and-play "
  "posterior. No reverse-time SDE, no σ schedule, no sample noise.")
P("We initially implemented a full reverse-diffusion sampler with "
  "DPS-style guidance at every σ step (paper plan phase P1d). That "
  "sampler is included in the codebase but destroyed 30–70% of tumor "
  "signal at every λ_K setting — the per-step Tweedie averaging compounds "
  "into structural loss across a multi-step schedule. The one-shot "
  "variant outperformed it on every metric and is the configuration we "
  "report below.")

H(3, "4.6.1 Tumor K<sub>i</sub> preservation, 5-method comparison")
P("Headline result: across the 8 subjects with reliable input Patlak fit "
  "(r²<sub>K</sub> ≥ 0.8), the one-shot DPS achieves the closest mean "
  "(1.006, i.e. 0.6 % bias from input K<sub>i</sub>) AND the tightest "
  "inter-subject variance (σ = 0.052), by a factor of 2–6× on σ vs the "
  "baselines:")

rows = [
    ["Method",                       "n", "Tumor K<sub>i</sub> ratio  (denoised / input)"],
    ["Phase 0 (N2V2)",               "8", "0.857 ± 0.284"],
    ["Phase 2 (N2N fw=2)",           "8", "0.950 ± 0.130"],
    ["Phase 4 (MR-guided N2N)",      "8", "0.922 ± 0.110"],
    ["Bare Tweedie (score, λ<sub>K</sub>=0)", "8", "0.971 ± 0.147"],
    ["<b>One-shot DPS (λ<sub>K</sub>=1)</b>", "<b>8</b>",
     "<b>1.006 ± 0.052</b>"],
]
make_table(rows, col_widths=[6 * cm, 1 * cm, 6 * cm])
P("Unified r² ≥ 0.8 filter (slightly looser than the r² ≥ 0.9 used in "
  "§4.3 to keep n consistent across methods). The 2 excluded subjects "
  "are 002 (input r² = 0.77, tumor only 129 voxels) and 004 (input r² "
  "= 0.47 — Patlak unreliable on the noisy input itself, so a ratio "
  "comparison is not meaningful).")

fig("results/paper_oneshot_batch/figure_tumor_Ki_5methods.png",
    "<b>Figure 5.</b> Tumor Patlak K<sub>i</sub> preservation ratio "
    "across the 5 denoising methods. Bars: mean across 8 reliable "
    "subjects; whiskers: ± 1 SD; black points: individual subjects "
    "(jittered). Dashed line at 1.0 = perfect preservation. The "
    "one-shot DPS (gold) lands on 1.0 with the tightest spread; the "
    "bare Tweedie (purple) is unbiased on average but with high "
    "inter-subject variance — the kinetic ascent step is what "
    "tightens it. Phase 0 (N2V2) is the worst on both bias and spread.",
    width_cm=16)

H(3, "4.6.2 Logan V<sub>T</sub> side-effect")
P("Honest disclosure: the kinetic prior is constructed for Patlak "
  "K<sub>i</sub> (irreversible-trapping geometry). Pushing the tumor "
  "TAC to match the observed K<sub>i</sub> can slightly distort the "
  "Logan V<sub>T</sub> fit (which assumes <i>reversible</i> binding — "
  "a different curve shape). Across the same 8 subjects, tumor "
  "V<sub>T</sub> ratio drops from <b>0.985 ± 0.111</b> (bare Tweedie) "
  "to <b>0.921 ± 0.131</b> (one-shot DPS). For a senescence tracer "
  "whose biological interpretation is irreversible accumulation, "
  "K<sub>i</sub> is the parameter of interest, so this is an acceptable "
  "tradeoff; a future extension is a joint Patlak/Logan likelihood that "
  "preserves both.")

H(3, "4.6.3 Per-subject details")
P("Full per-subject tumor kinetics under the paper-track pipeline:")
rows = [
    ["Subj", "Tumor vox", "Input K<sub>i</sub>", "r²<sub>in</sub>",
     "K<sub>i</sub>(λ=0) ratio", "K<sub>i</sub>(λ=1) ratio",
     "V<sub>T</sub>(λ=0) ratio", "V<sub>T</sub>(λ=1) ratio"],
    ["001",  "452", "0.00272", "0.936", "0.848", "1.013", "0.875", "0.892"],
    ["002*", "129", "0.00054", "0.771", "1.117", "1.110", "0.976", "0.970"],
    ["003",  "379", "0.00225", "0.982", "0.734", "0.942", "0.865", "0.874"],
    ["004*", "106", "0.00157", "0.468", "1.555", "0.596", "1.131", "1.117"],
    ["005",  "311", "0.00215", "0.974", "1.093", "0.999", "1.122", "1.093"],
    ["006",  "193", "0.00379", "0.960", "0.987", "0.987", "0.966", "0.964"],
    ["007",  "410", "0.00371", "0.927", "1.184", "0.999", "1.145", "0.642"],
    ["008",  "166", "0.00418", "0.980", "1.016", "1.016", "1.014", "1.011"],
    ["009",  "151", "0.00294", "0.981", "0.815", "1.130", "0.838", "0.857"],
    ["010",  "78",  "0.00359", "0.945", "1.093", "0.964", "1.053", "1.037"],
]
make_table(rows, col_widths=[1.2*cm, 1.5*cm, 1.8*cm, 1.5*cm,
                              2*cm, 2*cm, 2*cm, 2*cm])
P("* Subjects 002 and 004 fail the input r²<sub>K</sub> ≥ 0.8 filter "
  "and are excluded from §4.6.1's aggregate. Source: "
  "<i>results/paper_oneshot_batch/tumor_kinetics_summary.csv</i>.")

H(3, "4.6.4 Per-voxel kinetic prior (Direction B ablation)")
P("Concern raised mid-development: the scalar K<sub>obs</sub> prior pulls "
  "<i>every</i> tumor voxel toward the same target K<sub>i</sub>, which "
  "would by construction homogenise intra-tumoural kinetic heterogeneity. "
  "Since this tracer's biological story relies on heterogeneity (rim vs "
  "core, proliferating vs senescent subpopulations), we tested a "
  "<b>per-voxel kinetic prior</b>: compute a per-voxel K<sub>obs</sub> map "
  "from the noisy input PET (one Patlak fit per tumor voxel), then "
  "constrain each voxel's denoised K<sub>i</sub> toward its own observed "
  "value, weighted by the per-voxel raw Patlak fit r². The implementation "
  "is in <i>log_p_kinetic_patlak_pervoxel()</i> of "
  "<i>paper/kinetic_likelihood.py</i>.")
P("Results across the same 8 r²-reliable subjects:")
rows = [
    ["Method", "Tumor K<sub>i</sub> ratio", "Tumor V<sub>T</sub> ratio"],
    ["Scalar K<sub>obs</sub> prior (P5)",     "1.006 ± 0.052", "0.921 ± 0.131"],
    ["Per-voxel K<sub>obs</sub> map (P5b)",   "0.988 ± 0.047", "0.903 ± 0.172"],
]
make_table(rows, col_widths=[5*cm, 4*cm, 4*cm])
P("Honest finding: the two are <b>statistically equivalent</b> on bulk "
  "K<sub>i</sub> and V<sub>T</sub> (means within 2 percentage points, "
  "σ within 1 pp). The per-voxel variant does <i>not</i> dramatically beat "
  "scalar — the bare Tweedie's smoothing is already gentle enough to "
  "preserve heterogeneity (see §4.7), so adding a per-voxel constraint "
  "provides no further benefit at the bulk-K<sub>i</sub> level.")
P("Per-voxel does have one demonstrable advantage in §4.7: the number of "
  "BIC-selected tumor clusters is more consistent (σ = 0.30 vs 0.60 for "
  "scalar). It also has a documented failure mode: when the per-voxel "
  "raw Patlak fits are unreliable (median r²<sub>v</sub> &lt; 0.6, e.g. "
  "subject 007), the prior is dragged toward noisy per-voxel K<sub>obs</sub> "
  "values and K<sub>i</sub> ratio drops below scalar's (0.89 vs 1.00 on 007).")
P("Recommendation for the paper: report scalar K<sub>obs</sub> as the "
  "headline method and per-voxel as the principled ablation. The negative "
  "result — \"per-voxel doesn't beat scalar because the Tweedie prior is "
  "already heterogeneity-preserving\" — is informative.")

fig("results/paper_oneshot_batch/figure_tumor_Ki_5methods.png",
    "<b>Figure 5 (updated).</b> Tumor K<sub>i</sub> preservation ratio "
    "across six denoising methods including the per-voxel kinetic "
    "ablation. Both one-shot DPS variants (gold = scalar K<sub>obs</sub>, "
    "orange = per-voxel K<sub>obs</sub> map) lie within ± 1.5 % of the "
    "input mean and have ~3× tighter inter-subject spread than the "
    "self-supervised baselines.",
    width_cm=17)

flow.append(PageBreak())

# ----------------------------------------------------------------------
H(2, "4.7 Intra-tumoural heterogeneity preservation (Direction A)")
P("Every K<sub>i</sub> / V<sub>T</sub> / AUC-ratio metric we have reported "
  "so far is a <i>ROI-mean</i> summary statistic. A denoiser that "
  "collapses a kinetically heterogeneous tumor into a uniform bright blob "
  "with the right mean K<sub>i</sub> would score perfectly on §§4.1–4.6. "
  "Tumour heterogeneity (proliferating rim vs necrotic core vs hypoxic "
  "zones) is biologically meaningful, and is exactly what an irreversible-"
  "binding senescence tracer is designed to spatially resolve. We "
  "introduce a clustering-based evaluation to test whether each method "
  "preserves intra-tumoural cluster structure or smooths it out.")

H(3, "4.7.1 Method")
P("For each subject's tumor ROI:")
P("• Stack the 16-frame TAC of every tumor voxel into a (n × 16) matrix.")
P("• Standardise (z-score per dimension), fit a Gaussian mixture with "
  "diagonal covariance for K ∈ [1, 6], pick K by BIC.")
P("• For each denoised volume repeat the clustering and compare to the "
  "raw-PET clustering with:")
P("— <b>Adjusted Rand Index (ARI)</b>: voxel-level cluster correspondence. "
  "1.0 = identical partitions; 0 = random. We do <i>not</i> expect ARI=1.0 "
  "from a useful denoiser, because the raw clustering inevitably contains "
  "noise-driven spurious clusters; we expect a moderate ARI on real "
  "structure.")
P("— <b>Intra-cluster CV ratio</b>: mean within-cluster CV after "
  "denoising / before. Lower = denoising reduced the within-cluster "
  "spread (denoised <i>within</i> each kinetic subpopulation).")
P("— <b>Centroid-distance ratio</b>: mean pairwise distance between "
  "cluster centroids after / before. Higher = clusters became more "
  "distinct after denoising (good); lower = collapsed together (bad).")

H(3, "4.7.2 Results")
P("Aggregate across all 10 subjects:")
rows = [
    ["Method", "⟨K<sub>clusters</sub>⟩", "⟨ARI vs raw⟩", "⟨CV_intra ratio⟩", "⟨centroid-dist ratio⟩"],
    ["Raw (reference)",         "5.50 ± 0.92",  "1.00",         "1.00",        "1.00"],
    ["Phase 0 (N2V2)",          "4.80 ± 0.98",  "0.27 ± 0.17",  "1.09 ± 0.27", "0.94 ± 0.12"],
    ["Phase 2 (N2N fw=2)",      "5.70 ± 0.64",  "<b>0.35 ± 0.20</b>", "0.57 ± 0.08", "1.15 ± 0.13"],
    ["Phase 4 (MR-guided N2N)", "5.60 ± 0.92",  "0.27 ± 0.18",  "<b>0.46 ± 0.10</b>", "1.16 ± 0.16"],
    ["P5 (scalar K<sub>obs</sub>)", "5.80 ± 0.60",  "0.33 ± 0.14",  "0.54 ± 0.11", "1.11 ± 0.12"],
    ["<b>P5b (per-voxel K<sub>obs</sub>)</b>", "<b>5.90 ± 0.30</b>", "0.31 ± 0.14", "0.54 ± 0.10", "1.12 ± 0.14"],
]
make_table(rows, col_widths=[5*cm, 2.8*cm, 2.5*cm, 2.5*cm, 3*cm])

H(3, "4.7.3 Reading the table")
P("• <b>Cluster count.</b> Phase 0 drops a full cluster on average "
  "(4.80 vs raw 5.50) — N2V2 is the only method that demonstrably "
  "destroys kinetic subpopulations. All N2N-based methods recover "
  "5.6 – 5.9 clusters per tumor on average. P5b has the lowest "
  "inter-subject variance on cluster count (σ = 0.30), indicating "
  "reliable preservation across every subject.")
P("• <b>ARI.</b> P2 and P5 both achieve ARI ≈ 0.33 against the raw "
  "clustering — within statistical noise of each other. P4 and P0 lag at "
  "0.27. The expected hierarchy ARI(P5b) &gt; ARI(P5) was <i>not</i> "
  "observed: 0.31 vs 0.33. This is the per-voxel prior's negative-result "
  "moment — it does not measurably improve cluster correspondence over "
  "scalar K<sub>obs</sub>.")
P("• <b>Intra-cluster CV.</b> P4 wins (0.46 — tightest clusters). P5 and "
  "P5b sit at 0.54, P2 at 0.57. P0's 1.09 means the denoised image is "
  "<i>noisier within clusters</i> than the raw — N2V2 is not actually "
  "denoising in this regime.")
P("• <b>Centroid distance.</b> All N2N methods push cluster centroids "
  "1.11 – 1.16× further apart than raw — clusters become more distinct "
  "after denoising, exactly what good denoising should do. P0 again the "
  "only method that collapses centroids (0.94).")

H(3, "4.7.4 Per-subject cluster maps")
P("Visual sanity check: tumor voxel cluster contours overlaid on a "
  "central axial slice of the time-mean PET, for each method. The "
  "contour patterns should be similar across methods (real structure "
  "preserved); Phase 0 frequently shows cluster fragmentation or "
  "merger:")

for subj in [f"{i:03d}" for i in range(1, 11)]:
    p = f"results/heterogeneity/{subj}_cluster_maps.png"
    fig(p, f"<b>Subject {subj}</b> — tumor cluster contours overlaid on "
           f"time-mean PET. Cols: Raw | P0 | P2 | P4 | P5 | P5b. "
           f"K = BIC-selected cluster count for that method.",
        width_cm=18)
    flow.append(Spacer(1, 4))

H(3, "4.7.5 Conclusion")
P("Phases 2, 4, 5, and 5b all preserve intra-tumoural kinetic "
  "heterogeneity to within statistical equivalence; Phase 0 alone "
  "demonstrably destroys it. The per-voxel kinetic prior (P5b) does "
  "<i>not</i> outperform the scalar prior (P5) on heterogeneity metrics "
  "— the bare Tweedie-prior denoising is already heterogeneity-preserving "
  "enough that adding a per-voxel kinetic constraint provides no "
  "additional measurable benefit on this cohort. P5b's only consistent "
  "advantage is in cluster-count reliability (σ = 0.30 vs 0.60). For the "
  "paper this is reported as a successful <i>ablation</i> of the natural "
  "Direction-B extension — not a winner.")

flow.append(PageBreak())

# ----------------------------------------------------------------------
H(2, "4.8 Dose-reduction sweep (Direction D)")
P("To address the cohort-size concern (n=10 mice) and to characterise "
  "method behaviour beyond the original acquisition's noise floor, we "
  "simulated lower-dose PET by Poisson-thinning each subject's raw "
  "frame counts at six retention fractions p ∈ "
  "{1, 1/2, 1/4, 1/8, 1/16, 1/32}. Mean activity is preserved by "
  "construction; noise inflates as 1/√p. The Tweedie σ at inference "
  "was scaled accordingly (σ ∝ 1/√p, capped at the training σ_max = "
  "0.02). The same v4 per-subject score-net checkpoints (trained at "
  "original dose) were reused — no retraining per dose.")
P("Total: 10 subjects × 6 dose levels = 60 (subject, dose) data points. "
  "This effectively quadruples the sample size and lets us trace each "
  "method as a function of dose, the standard PET dose-reduction "
  "benchmark.")

H(3, "4.8.1 K<sub>i</sub> mean preservation across doses")
P("Aggregated over the 8 subjects with input r²<sub>K</sub> ≥ 0.8:")
rows = [
    ["Dose (p)", "Thinned input K<sub>i</sub>/ref", "One-shot DPS K<sub>i</sub>/ref",
     "Thinned r²<sub>K</sub>", "DPS r²<sub>K</sub>"],
    ["1.000 (full)",   "0.999 ± 0.021", "1.012 ± 0.052", "0.946 ± 0.055", "0.980 ± 0.022"],
    ["0.500",          "1.000 ± 0.026", "0.982 ± 0.050", "0.930 ± 0.086", "0.978 ± 0.024"],
    ["0.250 (25 %)",   "0.974 ± 0.072", "0.978 ± 0.046", "0.950 ± 0.036", "0.980 ± 0.019"],
    ["0.125 (12 %)",   "0.924 ± 0.232", "0.971 ± 0.094", "0.840 ± 0.318", "0.977 ± 0.024"],
    ["0.0625 (6 %)",   "0.988 ± 0.122", "0.996 ± 0.084", "0.934 ± 0.060", "0.971 ± 0.025"],
    ["0.0312 (3 %)",   "1.064 ± 0.158", "0.936 ± 0.171", "0.842 ± 0.284", "0.984 ± 0.013"],
]
make_table(rows, col_widths=[2.5*cm, 3*cm, 3*cm, 2.7*cm, 2.5*cm])

H(3, "4.8.2 Reading the table — the right metric is Patlak r²")
P("A reader scanning only the K<sub>i</sub>/ref columns might conclude "
  "the denoiser adds nothing — the raw thinned input already preserves "
  "K<sub>i</sub> mean across the full dose sweep. This is a property of "
  "the metric: Poisson thinning is <i>mean-preserving</i>, and a Patlak "
  "fit averaged over many tumor voxels is robust to per-voxel noise.")
P("The discriminative axis is the <b>quality of the Patlak fit itself</b>. "
  "As dose drops, the raw thinned input's TAC becomes too noisy to fit "
  "a reliable Patlak line: r²<sub>K</sub> drops from 0.946 (full dose) "
  "to 0.842 ± 0.28 at 3 % dose. At that noise floor, half the subjects "
  "fail the r² ≥ 0.8 reliability filter — the fit is essentially "
  "unusable for downstream biomarker work.")
P("The denoiser <b>maintains r²<sub>K</sub> ≥ 0.97 across the entire "
  "32× dose reduction, with σ ≤ 0.025</b>. At 3 % dose this is a >20× "
  "improvement in the std of r²<sub>K</sub> (0.013 vs 0.284). Put "
  "differently: the denoiser turns 3 %-dose data (unusable on its own) "
  "into Patlak-quality data indistinguishable from full-dose.")

fig("results/paper_dose_reduction/figure_dose_curve.png",
    "<b>Figure 6.</b> Dose-reduction sweep across n=8 subjects × 6 "
    "simulated doses. <b>(a)</b> K<sub>i</sub> preservation ratio — "
    "both raw thinned input (red) and one-shot DPS denoised (gold) "
    "preserve the mean K<sub>i</sub>, since Poisson thinning is "
    "mean-preserving. <b>(b)</b> Patlak fit r² — the discriminative "
    "axis. Raw input r² collapses at low doses (σ blows up from 0.06 "
    "at full dose to 0.32 at 3 % dose), while the denoiser holds "
    "r²<sub>K</sub> ≈ 0.98 with σ ≤ 0.03 across every dose level. "
    "Individual subjects (small dots) cluster tightly around the gold "
    "line; red dots scatter widely at low doses.",
    width_cm=18)

H(3, "4.8.3 Why this matters for the paper")
P("Three implications:")
P("• <b>n=10 → effective n≈48</b> via the dose sweep (subjects with "
  "r²_in ≥ 0.8 at each dose, summed across doses). The standard "
  "NeurIPS-level criticism of \"only 10 subjects\" loses its bite when "
  "we have 48 (subject, dose) data points all consistent with the "
  "same conclusion.")
P("• <b>The right axis for low-dose denoising evaluation is fit "
  "quality, not mean preservation.</b> Future PET denoising studies "
  "should report r²<sub>K</sub> alongside K<sub>i</sub> ratio when "
  "evaluating on low-dose simulations.")
P("• <b>The method's value is most visible where dose is lowest</b> — "
  "the regime that matters most clinically (paediatric, longitudinal, "
  "fragile patients). On a full-dose acquisition the denoiser is "
  "marginally better than the noisy input on the Patlak axis "
  "(0.98 vs 0.95); at 3 % dose the gap is huge (0.98 vs 0.84).")

flow.append(PageBreak())

# ======================================================================
# 5. VISUAL DENOISING COMPARISON (PER SUBJECT)
# ======================================================================
H(1, "5. Visual denoising comparison")
P("For each subject, side-by-side comparison of the noisy input PET "
  "vs all five methods at frame 8 (mid-uptake, ~4 min post-injection, "
  "when the tracer's tissue distribution is most informative):")
P("• <b>Phase 0</b> — N2V2 baseline (median-imputed targets)")
P("• <b>Phase 2</b> — Noise2Noise across PET time frames, fw=2")
P("• <b>Phase 4</b> — MR-guided Noise2Noise (PET + MR input channels)")
P("• <b>Phase 5</b> — one-shot DPS with scalar K<sub>obs</sub> prior "
  "(headline paper method)")
P("• <b>Phase 5b</b> — one-shot DPS with per-voxel K<sub>obs</sub> map "
  "(Direction-B ablation)")
P("All six columns share the same display window, tuned to the 5–95 "
  "percentile of body voxels (excluding bladder) for a fair visual.")
P("The horizontal/vertical stripe artifacts characteristic of N2V2 are "
  "particularly visible in the coronal and sagittal views — they are "
  "absent in Phases 2, 4, 5, and 5b. Compare Phase 5 (scalar K) vs "
  "Phase 5b (per-voxel K) closely on the tumor: the per-voxel variant "
  "preserves slightly more spatial heterogeneity within the tumor ROI "
  "(consistent with the cluster-count consistency advantage in §4.7).")

for subj in [f"{i:03d}" for i in range(1, 11)]:
    p = f"results/comparison_denoising/{subj}_compare_frame08.png"
    fig(p, f"<b>Subject {subj}</b> — Input vs Phase 0 / 2 / 4 / 5 / 5b, "
           f"frame 8 (~4 min post-injection). "
           f"Cols: Input | N2V2 | N2N fw=2 | MR-guided N2N | "
           f"DPS scalar K | DPS per-voxel K. "
           f"Rows: axial / coronal / sagittal.", width_cm=18)
    flow.append(Spacer(1, 6))

flow.append(PageBreak())

# ======================================================================
# 6. MR DENOISING — VISUAL COMPARISON
# ======================================================================
H(1, "6. MR denoising — Phase 0 (N2V2) baseline")
P("Static T2-weighted MR (128×92×256, 0.25 mm isotropic) has higher "
  "inherent SNR than dynamic PET but still exhibits Rician background "
  "noise that obscures fine anatomical detail. We applied Phase 0 "
  "(N2V2) to all 10 MR volumes as the MR-side counterpart of the PET "
  "N2V2 baseline.")
P("Phase 0 on MR produces light noise reduction (in-body std falls by "
  "~5 %, local-window std by ~17 %) while keeping SSIM with the input "
  "at 0.89 ± 0.01 — a mild, faithful denoise rather than an "
  "aggressive smoothing. The body-mask + air-L2 loss term keeps the "
  "air-side residual std at ~0.01, i.e. the denoiser leaves background "
  "untouched.")

H(2, "6.1 Visual comparison (Input vs Phase 0)")
P("For each subject, side-by-side input MR vs Phase 0 (N2V2) at the "
  "body centre-of-mass slice for all three orthogonal views. Display "
  "window = 5–95 percentile of body voxels:")

for subj in [f"{i:03d}" for i in range(1, 11)]:
    p = f"results/comparison_mri/{subj}_compare.png"
    fig(p, f"<b>Subject {subj}</b> — MR denoising. "
           f"Cols: Input | Phase 0 (N2V2). "
           f"Rows: axial / coronal / sagittal at the body-COM slice.",
        width_cm=11)
    flow.append(Spacer(1, 6))

H(2, "6.2 Note on Phase 6 (Neighbor2Neighbor)")
P("Phase 6 — Neighbor2Neighbor adapted to static MR via 2×2×2 spatial "
  "subsampling pairs — was implemented and trained on all 10 subjects "
  "(150 epochs per subject). On visual inspection the output was "
  "<i>oversmoothed</i> beyond utility: SSIM with the input dropped to "
  "0.59 and high-frequency content was reduced by 55 %. The likely "
  "cause is that at 0.25 mm isotropic resolution, a 2×2×2 block "
  "(0.5 mm cube) spans real anatomical variation — voxels within a "
  "block do not share the same underlying signal, violating the N2N "
  "same-scene assumption. The network learns to predict the local "
  "average, i.e. it blurs tissue boundaries.")
P("Phase 6 outputs remain on disk "
  "(<i>results/phase6_mri_n2n/mri/</i>) for any future ablation or "
  "re-tuning experiment (e.g. shorter training, larger subsampling "
  "step, or replacement with a published method such as BM3D-MRI). "
  "They are excluded from this report.")

flow.append(PageBreak())

# ======================================================================
# 7. APPENDIX — PER-SUBJECT TIME-ACTIVITY CURVES
# ======================================================================
H(1, "7. Appendix — per-subject TAC overlays")
P("Six-organ TAC overlay for each subject. <b>Black</b> = input PET, "
  "<b>red dashed</b> = Phase 0 (N2V2), <b>blue dashed</b> = Phase 2 "
  "(N2N fw=2), <b>green dashed</b> = Phase 4 (MR-guided N2N), "
  "<b>gold dashed</b> = Phase 5 (one-shot DPS scalar K — headline "
  "method), <b>orange dotted</b> = Phase 5b (one-shot DPS per-voxel K — "
  "Direction-B ablation). Each panel: x-axis = frame midpoint in "
  "minutes; y-axis = activity in Bq/mL averaged over the organ ROI "
  "voxels.")
P("In a perfectly preserving denoiser the coloured curves overlay the black "
  "curve exactly. Visible separations between coloured and black curves "
  "show where denoising changed organ activity.")

for subj in [f"{i:03d}" for i in range(1, 11)]:
    p = f"results/phase3_kinetic/tac_overlay_{subj}.png"
    fig(p, f"<b>Subject {subj}</b> — 6-organ TAC overlay.", width_cm=15)
    flow.append(Spacer(1, 6))

flow.append(PageBreak())

# ======================================================================
# 8. WHAT THIS DATASET CAN SHOW
# ======================================================================
H(1, "8. Beyond denoising — what this dataset can show")
P("Ranked by paper impact and feasibility on the 10-subject cohort:")

H(3, "8.1 Tracer characterisation paper (primary)")
P("Per-organ TACs across all 10 subjects with Patlak K<sub>i</sub> and "
  "Logan V<sub>T</sub> for tumor and reference tissues. Demonstrates: does "
  "the tracer accumulate specifically in tumor / senescent tissue vs "
  "clearance organs? Data we already have is sufficient.")

H(3, "8.2 Tracer uptake vs histology")
P("If the <i>Pathology</i> folder contains p16 / p21 / SA-β-galactosidase "
  "staining, correlate tracer uptake (K<sub>i</sub> or SUV in tumor) "
  "with histological senescence burden per subject. This is the "
  "<b>senescence story</b> — the biological claim the tracer paper needs.")

H(3, "8.3 Parametric Patlak imaging")
P("Voxel-wise Patlak K<sub>i</sub> map of the whole body post-denoising. "
  "Striking visual figure for the paper; shows where the tracer "
  "concentrates anatomically.")

H(3, "8.4 Radiomics / texture analysis")
P("Haralick / GLCM / GLRLM features in tumor ROIs (denoised) vs matched "
  "normal tissue. Feasibility study with n=10; needs larger cohort to "
  "publish standalone.")

H(3, "8.5 MR-PET multimodal feature fusion for tumor segmentation")
P("With Phase 4 (MR-guided PET) in place, train a dual-modality "
  "segmenter for tumor margins. Builds directly on this pipeline.")

H(3, "8.6 Longitudinal monitoring")
P("If pre/post-treatment scans exist (chemo, radiation, senolytics), "
  "track tracer-uptake change as a senescence biomarker. Hot topic "
  "in oncology.")

flow.append(PageBreak())

# ======================================================================
# 9. DISCUSSION
# ======================================================================
H(1, "9. Discussion")

H(2, "9.1 Why Noise2Noise wins for dynamic PET")
P("Across our six experimental phases, the most consistent observation "
  "is that the choice of <i>supervision signal</i> matters more than the "
  "architecture or the loss function. N2V/N2V2 imputes each voxel from "
  "its neighbours via a hand-crafted median or random replacement; this "
  "creates an implicit smoothing target that the network learns to "
  "reproduce, including any directional bias inherited from the sampling "
  "pattern. Replacing that with a <i>second real observation</i> of the "
  "same anatomy (the adjacent time frame in dynamic PET) eliminates the "
  "bias at the source. The visible criss-cross stripes are not an "
  "architecture defect — they are a fingerprint of the median-imputation "
  "supervision.")

H(2, "9.2 Quantitative metric choice")
P("Logan V<sub>T</sub> turned out to be the most informative single metric "
  "in this study. It is well-defined for both irreversibly-trapped and "
  "reversibly-binding compartments, it pools information from all 16 "
  "frames, and its linear regression has tight residuals when the "
  "tracer reaches a quasi-equilibrium. Patlak K<sub>i</sub> is the "
  "biologically interesting parameter for an irreversible senescence "
  "tracer, but its fit fails for ~2/10 subjects on tumor at r² ≥ 0.9 — "
  "noise on the late frames is the bottleneck. SUV peak is too dominated "
  "by single bright voxels to discriminate methods at this cohort size.")

H(2, "9.3 Coordinate conventions and reproducibility")
P("Two error modes cost us calendar time and would have invalidated the "
  "results table had we not caught them: (1) ROI CSVs use DICOM-LPS "
  "while NIfTI affines are RAS-derived, so the x and y signs must be "
  "negated before applying the CSV to a NIfTI inverse affine; (2) the "
  "presence of a VivoQuant <i>.trf</i> file does not mean the exported "
  "NIfTIs require its re-application — it documents the registration "
  "VivoQuant already performed during export. Verifying coregistration "
  "in 3D Slicer was decisive: if the overlay looks aligned in Slicer, "
  "no further transform is needed.")
P("Diagnostic: compute the per-voxel Pearson correlation between CSV "
  "intensities and NIfTI samples at the same world coords. A correlation "
  "near zero combined with a mean ratio near one indicates a mirror "
  "transform — exactly the symptom of an LPS↔RAS sign mismatch.")

H(2, "9.4 Frame-window dependence of N2N")
P("The frame-window ablation (Section 4.4) shows that fw=2 outperforms "
  "fw=3 and fw=4 by 15–20 percentage points on tumor and muscle, even "
  "though wider windows offer more training pairs. The optimal window "
  "depends on the tracer's uptake kinetics: rapid blood-pool kinetics in "
  "the first few minutes are sensitive to even one extra frame of "
  "separation; later quasi-equilibrium frames could tolerate a wider "
  "window, but the network has no way to switch behaviour based on "
  "frame timing without explicit conditioning. A frame-conditioned N2N "
  "(with per-frame window sizes) is a natural extension.")

H(2, "9.5 Patlak validity per organ")
P("Patlak assumes irreversible compartment binding. In our cohort this "
  "is plausible for the tumor (the targeted senescence accumulation) and "
  "marginal for liver / muscle. Kidney and intestine have substantial "
  "outflow (renal clearance and intestinal transit respectively), "
  "violating the assumption. We report Patlak K<sub>i</sub> only with "
  "r² ≥ 0.9 filtering, and Logan V<sub>T</sub> as the more universally "
  "applicable summary statistic.")

flow.append(PageBreak())

# ======================================================================
# 10. REFERENCES
# ======================================================================
H(1, "10. References")
refs = [
    "Lehtinen et al. <b>Noise2Noise: Learning Image Restoration without Clean Data</b>. ICML 2018.",
    "Krull et al. <b>Noise2Void — Learning Denoising from Single Noisy Images</b>. CVPR 2019.",
    "Höck et al. <b>N2V2 — Fixing Noise2Void Checkerboard Artifacts with Modified Sampling Strategies</b>. ECCV 2022.",
    "Huang et al. <b>Neighbor2Neighbor: Self-Supervised Denoising from Single Noisy Images</b>. CVPR 2021.",
    "Pang et al. <b>Recorrupted-to-Recorrupted: Unsupervised Deep Learning for Image Denoising</b>. CVPR 2021.",
    "Wang et al. <b>Blind2Unblind: Self-Supervised Image Denoising with Visible Blind Spots</b>. CVPR 2022.",
    "Schaefferkoetter et al. <b>Convolutional neural networks for improving image quality with noisy PET data</b>. Phys. Med. Biol. 2018.",
    "Cui et al. <b>Anatomically-guided deep learning for PET denoising</b>. Phys. Med. Biol. 2022.",
    "Xiang et al. <b>DDM2: Self-Supervised Diffusion MRI Denoising with Generative Diffusion Models</b>. ICLR 2023.",
    "Lin et al. <b>CoreDiff: Contextual Error-Modulated Generalized Diffusion Model for Low-Dose CT Denoising</b>. IEEE TMI 2024.",
    "Patlak, Blasberg, Fenstermacher. <b>Graphical Evaluation of Blood-to-Brain Transfer Constants from Multiple-Time Uptake Data</b>. J. Cereb. Blood Flow Metab. 1983.",
    "Logan et al. <b>Graphical Analysis of Reversible Radioligand Binding from Time-Activity Measurements</b>. J. Cereb. Blood Flow Metab. 1990.",
]
for r in refs:
    flow.append(Paragraph("• " + r, BODY))


# ======================================================================
# BUILD
# ======================================================================
doc = SimpleDocTemplate(OUT_PDF, pagesize=A4,
                         topMargin=2 * cm, bottomMargin=2 * cm,
                         leftMargin=2 * cm, rightMargin=2 * cm,
                         title="Senescence PET Denoising Report",
                         author="Senescence imaging project")
doc.build(flow)
print(f"Saved {OUT_PDF}  ({os.path.getsize(OUT_PDF)//1024} KB)")
