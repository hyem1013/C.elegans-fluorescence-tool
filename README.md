# C. elegans BZ555 Fluorescence Quantification (Web + Reporting)

FastAPI-based tool that **reproduces our lab’s ImageJ-style fluorescence quantification** for dopaminergic neurons in *C. elegans* BZ555, and generates **Excel + QC artifacts (plots + overlays + stats)** for quick review and paper-ready figures.

## Why
Manual ImageJ quantification is slow and hard to reproduce, especially in **6-OHDA samples** where neurons are partially lost.  
This tool automates the workflow: **Upload → Grouping/Bulk apply → Quantify → Report → Download**.

## What it does
- Upload one experiment folder (multiple group folders supported)
- Auto-group samples from folder names + **Bulk apply** to fix labels quickly
- Run segmentation-based quantification (U-Net) + QC overlays
- Generate **Excel report (result.xlsx)** + **QC zip (qc.zip)** + plots
- Review results in a simple web UI and download artifacts

## Experiment auto-detection (WT vs RNAi)
The tool infers experiment type from detected groups:
- **WT mode**: Control / 6-OHDA / Levodopa / Treatment (and optional Other groups)
- **RNAi mode**: E.V* and/or daf-16* groups detected → RNAi calculations enabled  
  (e.g., E.V, E.V(6), E.V(L), E.V(Treat), daf-16, daf-16(6), daf-16(L), daf-16(Treat))

> “Other” groups are supported via Bulk apply (custom label), and must be included in reporting/plots.

## Reporting (Excel + plots)
Outputs are generated per run under:
- `results/result_YYYY-MM-DD/`
  - `result_YYYY-MM-DD.xlsx`
  - `qc_YYYY-MM-DD.zip`
  - `plots/*.png`

### Excel contents (high-level)
- **Sheet 1: per_image**
  - group, idx, filename, roi_area_px
  - head_intden, bg_intden, corrected_intensity (same definition as our reference Excel)
  - group mean/std/SEM + baseline p-value + significance stars
- **Sheet 2: report**
  - calculation guide (formulas + meaning)
  - summary table + stats table (Welch t-test)
  - recovery tables (WT and RNAi if available)
  - embedded plots (bar/box/recovery)

## Project layout
```text
c_elegans_web/
  app.py
  core/
    grouping.py
    model.py
    quant.py
    reporting.py
  templates/
  static/
  uploads/   # generated
  outputs/   # generated
  results/   # generated

