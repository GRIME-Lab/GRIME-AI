# TerraLens AI

**Ground-based ecohydrological image intelligence — measurement, analysis, and monitoring from ordinary cameras.**

TerraLens AI turns time-lapse imagery from fixed field cameras into quantitative, defensible environmental measurements: water levels from staff gauges, surface-condition classification, region-of-interest metrics, and correlation against in-situ sensor data — powered by modern segmentation models and an extensible plugin architecture.

> **Status: private, proprietary, in active development.** This repository is not public. Portions of this document describe planned capabilities and are marked accordingly.

---

## Overview

TerraLens AI is a commercial product for extracting scientific measurements from ground-based, repeat photography of rivers, streams, and other environmental sites. It builds on proven segmentation and image-management foundations and layers on a redesigned interface, a plugin system for specialized analyses, and new measurement capabilities aimed at operational monitoring.

Typical uses:

- **Staff-gauge stage reading** — automatically measure water level (distance below a datum) from a segmented gauge, with the scale registered per-frame by reading the gauge's own printed numbers.
- **Surface-state classification** — label the condition of a scene or region (e.g., open water, snow, ice).
- **ROI analytics** — compute and track metrics over user-defined regions across a time series.
- **Sensor correlation** — relate image-derived metrics to external sensor records (CSV) for validation and analysis.

## Relationship to GRIME AI

TerraLens AI is a **fork of, and derivative work built upon, GRIME AI** (*GaugeCam Remote Image Manager Educational — Artificial Intelligence*), an open-source ecohydrology platform released under the **Apache License, Version 2.0**.

TerraLens AI diverges from GRIME AI with substantial user-interface changes, a runtime plugin system, additional measurement and analysis functionality, and product-specific packaging. It is maintained as an independent downstream product; it is **not** a distribution of GRIME AI and is not the same software.

Attribution and license details for the inherited components are in [Attribution & Notices](#attribution--notices) and [License](#license) below.

## Features

Current and planned capabilities (⏳ = planned / in progress):

- **Segmentation-driven measurement** using SAM2-based models on ground-based imagery.
- **Extract Gauge Measurements** — gauge mask → surface line → per-frame OCR-registered scale → distance `d` below the zero mark; zoomable original/overlay review; batch CSV export.
- **Surface State Classifier** — SVM / Random Forest classification of segmented regions.
- **Holdout Validation** — post-training validation over held-out seasons.
- **Correlation Analyzer** — image metrics vs. user-supplied sensor CSVs.
- **Plugin architecture** — drop-in tabs loaded at runtime from a user plugins folder, with guarded loading (a missing or broken plugin is skipped, never crashing the app).
- ⏳ **Redesigned operational UI** for monitoring workflows.
- ⏳ **Expanded gauge support** — additional gauge types, tilt correction, water-vs-snow discrimination.
- ⏳ **Additional export / reporting formats.**

*Feature availability depends on build and configuration; this list is a product description, not a guarantee of the current repository state.*

## Architecture

- **Core:** derived from GRIME AI's image-management and ML-segmentation foundation (SAM2 backends, dataset/annotation tooling, ROI analysis).
- **Plugins:** specialized tabs are distributed as standalone modules loaded from a plugins directory at runtime (path-based import; no reinstall required to add one). Each plugin declares a small manifest and is loaded defensively.
- **Proprietary layer:** TerraLens-specific UI, branding, and new functionality sit on top of the inherited open-source core.

## Installation

> Installation instructions are environment-specific and will be finalized as the product stabilizes.

Prerequisites (typical):

- Python 3.10+
- PyTorch + SAM2 with an appropriate model checkpoint
- OpenCV, NumPy, pandas
- Plugin-specific dependencies (e.g., EasyOCR for gauge OCR; scipy / seaborn / fpdf for correlation reports; joblib for the surface-state classifier)

```bash
# placeholder — see internal setup notes
python -m terralens
```

## Usage

> Detailed usage docs are in progress. In brief:

1. Launch the application.
2. Point it at a folder of predictions (original image, mask, and overlay per frame).
3. Select an analysis tab (built-in or plugin).
4. Review per-frame results and export the batch.

## Attribution & Notices

TerraLens AI is a derivative work of **GRIME AI**, used under the Apache License, Version 2.0. In accordance with that license:

- The full text of the Apache License 2.0 is retained in [`LICENSE-APACHE`](./LICENSE-APACHE).
- The upstream **`NOTICE`** file (where provided by GRIME AI) is retained in [`NOTICE`](./NOTICE), and its contents are reproduced in distributions of this product.
- Source files inherited from GRIME AI **retain their original copyright and license notices**.
- Source files that have been **modified** from their GRIME AI originals carry notices indicating that they were changed by the TerraLens AI project.

Upstream project: **GRIME AI** — https://github.com/GRIME-Lab/GRIME-AI

GRIME AI was developed at the University of Nebraska–Lincoln with support from the U.S. National Science Foundation and the U.S. Geological Survey. **This attribution identifies the origin of the inherited open-source components only.** TerraLens AI is an independent commercial product and is **not** endorsed by, affiliated with, or sponsored by the University of Nebraska–Lincoln, the National Science Foundation, the U.S. Geological Survey, or the GRIME AI project.

## License

TerraLens AI is distributed under a **dual arrangement**:

1. **Proprietary — TerraLens AI code and assets.**
   Copyright © 2026 John Edward Stranzl, Jr. All rights reserved.
   All TerraLens-specific source code, user interface, design, branding, documentation, and added functionality are proprietary and confidential. No license or permission to use, copy, modify, distribute, or create derivative works of these portions is granted except by an explicit written agreement with the copyright holder.

2. **Apache License 2.0 — inherited GRIME AI components.**
   Portions of this software are derived from GRIME AI and remain licensed under the Apache License, Version 2.0. You may obtain a copy of that license in [`LICENSE-APACHE`](./LICENSE-APACHE) or at http://www.apache.org/licenses/LICENSE-2.0. Those portions continue to be governed by the Apache License 2.0 and its notice requirements.

The Apache-licensed origin of the inherited components does not place the proprietary TerraLens AI additions under the Apache License. The combined product is offered under the proprietary terms above, with the inherited components' Apache-2.0 rights and notices preserved.

## Contact

**John Edward Stranzl, Jr.**
TerraLens AI

---

<sub>TerraLens AI is a trademark of its owner (application pending / common-law use). GRIME AI and other names are the property of their respective owners.</sub>
