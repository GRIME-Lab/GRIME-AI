---
title: 'GRIME AI: An open-source platform for integrated retrieval, quality control, and AI-driven analysis of environmental time-lapse imagery'
tags:
  - Python
  - ecohydrology
  - time-lapse imagery
  - environmental monitoring
  - computer vision
  - image segmentation
  - PhenoCam
  - NEON
  - USGS HIVIS
authors:
  - given-names: John E.
    surname: Stranzl
    suffix: Jr.
    orcid: 0000-0003-4942-8481
    corresponding: true
    affiliation: 1
  - name: Troy E. Gilmore
    orcid: 0000-0001-9939-4780
    affiliation: "1, 2"
  - given-names: Razin Bin
    surname: Issa
    orcid: 0000-0003-2283-3292
    affiliation: 2
  - name: Mary J. Harner
    orcid: 0000-0002-6545-8050
    affiliation: "3, 4"
  - name: Adam Caprez
    orcid: 0000-0002-4001-0073
    affiliation: 5
  - name: Jacob J. Blais
    orcid: 0000-0002-8617-0144
    affiliation: "6, 7"
  - name: Michael K. Fell
    orcid: 0000-0001-9713-749X
    affiliation: 8
  - name: Aaron R. Mittelstet
    orcid: 0000-0001-9857-5539
    affiliation: 2
  - name: R.M. Joeckel
    orcid: 0000-0002-6413-9736
    affiliation: 1
  - name: Kenneth W. Chapman
    orcid: 0000-0001-9940-263X
    affiliation: 1
  - name: Andrew D. Richardson
    orcid: 0000-0002-0148-6714
    affiliation: "7, 9"
affiliations:
  - name: School of Natural Resources – Conservation and Survey Division, University of Nebraska–Lincoln, United States
    index: 1
  - name: Biological Systems Engineering Department, University of Nebraska–Lincoln, United States
    index: 2
  - name: Department of Communication, University of Nebraska at Kearney, United States
    index: 3
  - name: Department of Biology, University of Nebraska at Kearney, United States
    index: 4
  - name: Holland Computing Center, University of Nebraska–Lincoln, United States
    index: 5
  - name: Department of Biological Sciences, Northern Arizona University, United States
    index: 6
  - name: Center for Ecosystem Science and Society, Northern Arizona University, United States
    index: 7
  - name: Information Technology Services, Northern Arizona University, United States
    index: 8
  - name: School of Informatics, Computing and Cyber Systems (SICCS), Northern Arizona University, United States
    index: 9
date: 15 December 2026
bibliography: paper.bib
---

# Summary

Ground-based time-lapse cameras are widely deployed across environmental monitoring networks, including the National Ecological Observatory Network [@neon2026], the PhenoCam Network [@richardson2018tracking], and the United States Geological Survey (USGS) Hydrologic Imagery Visualization and Information System [HIVIS\; @usgs2026hivis], to collect continuous imagery of diverse landscape features, including vegetation, stream channels, wetlands, and riparian ecosystems. Transforming these image collections into usable scientific data requires retrieving imagery from diverse network application programming interfaces (APIs), filtering for quality deficiencies, extracting quantitative features, and segmenting regions of interest.

GRIME AI (GaugeCam Remote Image Manager Educational — Artificial Intelligence) is an open-source Python platform that unifies these tasks within a single, documented application. It provides programmatic access to NEON, PhenoCam, and USGS HIVIS imagery as well as locally stored imagery; automated image triage detecting blur and exposure deficiencies; exploratory visualization tools; quantitative feature extraction including RGB-based greenness indices and texture metrics; and AI-powered semantic segmentation, primarily using Segment Anything Model 2 (SAM2) fine-tuned on site-specific annotated imagery.

# Statement of need

Ground-based time-lapse imagery is a rich and underutilized data source in environmental monitoring [@brinleybuckley2017capturing]. NEON, PhenoCam, and USGS HIVIS collectively operate thousands of cameras worldwide at field sites across diverse ecosystems and at stream gauging stations (1,184 HIVIS cameras as of December 2026), providing years to decades of continuous imagery. However, existing tools for systematically accessing, curating, and extracting quantitative information from these and other image collections remain fragmented across separate applications and workflows, and this becomes increasingly challenging when using multimodal data [e.g., @brinleybuckley2018eclipse; @brinleybuckley2021frog]. Scientists therefore write site-specific retrieval scripts, perform image quality control manually, and rely on different single-purpose tools for image annotation, feature extraction, and segmentation [e.g., @brinleybuckley2021hydroregime; @chapman2024stage]. Two further problems compound this fragmentation: archives frequently contain blur-degraded or exposure-corrupted frames that distort time-series analyses if undetected, and segmentation of water surfaces, vegetation, and other ecologically meaningful regions typically requires deep-learning expertise beyond that of many environmental scientists.

GRIME AI [@stranzl2026grimeai] addresses these problems through a unified platform emphasizing reproducibility and usability. Quality control produces structured audit trails, feature extraction reproduces PhenoCam Green Chromatic Coordinate (GCC) values on synthetic solid-color test images, and segmentation training and inference are accessible through both a graphical user interface (GUI) and a command-line interface (CLI). These capabilities streamline data handling and lower the technical expertise required for researchers to apply computer vision methods in environmental monitoring. GRIME AI is intended for researchers, educators, students, and science communicators working with environmental time-lapse imagery, from users without programming experience to those running large analyses on high-performance computing (HPC) systems; composite images and GIF and video animations support presentations and outreach. To our knowledge, no other open-source tool unifies these functions in a single application.

# State of the field

The tools available for ground-based time-lapse imagery analysis are typically designed for a single phenomenon, camera network, or processing step, as illustrated by the software in \autoref{tab:tools}. No existing tool integrates multi-network retrieval, automated quality control, reproducible feature extraction, and fine-tunable segmentation within a single packaged application; GRIME AI was therefore developed as an independent platform rather than as a contribution to an existing tool.

| Tool | Manual ROI | RGB metrics | Data retrieval | Auto QC | AI seg. | Other sources | GIF/ video | Edge det. |
|:----------------|:------:|:------:|:------:|:------:|:------:|:------:|:------:|:------:|
| GRIME AI | X | X | X | X | X | X | X | X |
| GRIME2 | X |  |  |  |  |  |  | X |
| xROI | X | X |  |  |  |  |  |  |
| python-vegindex | X | X |  |  |  |  |  |  |
| phenopix | X | X |  |  |  |  |  |  |
| PhenoAI |  | X |  |  | X |  |  |  |
| RIce-Net |  |  |  |  | X |  |  |  |

: Feature comparison of GRIME AI with related open-source tools. X indicates a supported feature; empty cells indicate the feature is not supported or not documented. Manual region-of-interest (ROI), interactive manual region-of-interest delineation; RGB metrics, RGB color metric extraction; Data retrieval, programmatic data retrieval; Auto quality control (QC), automated image quality control; AI seg., AI-based segmentation; Other sources, support for additional image repositories; GIF/video, GIF and video animation assembly; Edge det., dedicated edge detection algorithms. \label{tab:tools}

Tools: GRIME AI [@stranzl2026grimeai]; GRIME2 [@gilmore2026grime2]; xROI [@seyednasrollah2019data]; python-vegindex [@milliman2022vegindex]; phenopix [@filippa2016phenopix]; PhenoAI [@kumar2025phenoai]; RIce-Net [@ayyad2025rice].

The R packages xROI [@seyednasrollah2019data] and phenopix [@filippa2016phenopix] and the command-line package python-vegindex [@milliman2022vegindex] serve PhenoCam-style vegetation phenology workflows, providing region-of-interest (ROI) delineation and RGB color-metric extraction but no programmatic retrieval, automated quality control, or segmentation. PhenoAI [@kumar2025phenoai] adds deep-learning segmentation and GCC computation for PhenoCam data but remains scoped to forest phenology, without multi-network retrieval or quality control infrastructure. Retrieval packages are similarly network-specific: phenocamr [@hufkens2018integrated] downloads PhenoCam time series and neonUtilities [@lunch2025utilities] downloads NEON data products, but neither performs image quality control, feature extraction, or segmentation; GRIME AI uses neonUtilities internally for NEON data products.

The predecessor platform GRIME2 [@chapman2022technical; @gilmore2026grime2] performs automated water-level estimation from time-lapse imagery using a calibration target installed in the stream channel. It relies on edge detection at the water-target interface and requires a physical fiducial marker to be maintained at each site. GRIME AI extends beyond this paradigm by leveraging learned segmentation to identify water surfaces directly from scene content, eliminating the need for installed targets, while supporting a broader range of ecological phenomena than water level monitoring.

RIce-Net [@ayyad2025rice], a USGS-partnered framework for automated river ice detection, is the most architecturally similar published system. It combines a binary classifier to identify ice-affected images with a segmentation model that estimates the fraction of river covered by ice, focused on a single phenomenon (river ice) within a single camera network (USGS HIVIS). Its deployment artifact, however, consists of model weights and inference scripts without packaging or environment management. GRIME AI, in contrast, is built on a generalist, fine-tunable backbone (SAM2) applicable to water, vegetation, ice, sediment, and other phenomena across three camera networks, distributed as a Conda package and Docker container with a documented interface and HPC deployment pathway.

# Software design

GRIME AI is a desktop application, because a hosted web service needed infrastructure and staff the project’s funding could not support, and because a desktop application works in the field without internet access. The same application runs on servers through virtual desktops such as Open OnDemand.

GRIME AI is implemented in Python 3.11, with PyTorch 2.x as the deep learning backend and PyQt5 for its GUI. We chose PyQt5 because Qt applications run on Windows, macOS, and Linux without modification. GRIME AI’s own code is written entirely in Python, so it requires no compilation and runs on any platform where its dependencies install through Conda or Docker. The application is organized into functional tabs (\autoref{fig:neon-retrieval}, circular green buttons along the top) covering data retrieval, image triage, exploratory visualization, feature extraction, segmentation training, and inference, alongside a CLI entry point for batch processing on HPC systems. The data retrieval tab illustrates the general layout of the USGS, PhenoCam, and NEON tabs (\autoref{fig:neon-retrieval}). The user selects a monitoring site and reviews its details (\autoref{fig:neon-site-selection}), confirms scene content against a midday site preview (\autoref{fig:neon-site-preview}), checks one or more data products at that site (\autoref{fig:neon-product-selection}), and sets the date range and time window for the checked products before retrieval (\autoref{fig:neon-download-table}).

![GRIME AI NEON data retrieval interface: The NEON Sites tab, with four numbered regions shown at full scale in \autoref{fig:neon-site-selection} (site selection), \autoref{fig:neon-site-preview} (site preview), \autoref{fig:neon-product-selection} (data product selection), and \autoref{fig:neon-download-table} (product download table).\label{fig:neon-retrieval}](figures/figure01_neon_sites_tab.png){ width=100% }

![Site selection: The NEON site list, listing sites by four-letter code and full name, with Lake Barco (BARC) expanded to show its site details, including location, domain, and links to its related web pages.\label{fig:neon-site-selection}](figures/figure02_site_selection.png){ width=45% }

![Site preview: The site’s camera image closest to midday, used to confirm scene content before committing to a bulk download.\label{fig:neon-site-preview}](figures/figure03_site_preview.png){ width=85% }

![Data product selection: The products published for the selected site, with checkboxes for choosing any combination of products to download.\label{fig:neon-product-selection}](figures/figure04_data_product_selection.png){ width=45% }

![Product download table: One row per checked product, showing the months available, start and end dates, and, for image products, a time window. The All checked products row sets the dates and time window for every row at once, and each row can then be adjusted. The destination directory and Download control are below the table.\label{fig:neon-download-table}](figures/figure05_product_download_table.png){ width=85% }

These tabs correspond to successive stages of a single analysis pipeline, from raw imagery through to a fine-tuned segmentation model and its inference output (\autoref{fig:workflow}). The pipeline begins with retrieval, through a dedicated interface to each network’s API: NEON, PhenoCam, and USGS HIVIS. Image triage then applies Fast Fourier Transform (FFT) blur detection and brightness assessment, producing structured reports. Images flagged as deficient are retained rather than deleted, preserving them with a full audit trail for reprocessing at adjusted thresholds. Feature extraction computes Shannon entropy, gray-level co-occurrence matrix (GLCM) texture metrics, and RGB-based greenness indices including the GCC.

![GRIME AI workflow: Multi-network image retrieval through quality triage, feature extraction, annotation, model fine-tuning, and inference. Triage, feature extraction, annotation assembly, fine-tuning, and inference are available from both the graphical and command-line interfaces. Box colors: gray, image sources and user interfaces; blue, GRIME AI stages; orange, annotation (SAGE or CVAT); dashed tan, flagged images; green, outputs.\label{fig:workflow}](figures/figure06_grime_ai_workflow.png){ width=85% }

In developing the platform, we prioritized generality. GRIME AI uses SAM2-Large as its segmentation backbone, pretrained on the SA-1B image dataset (11 million images, 1.1 billion masks) and the SA-V video dataset [@ravi2024sam2]. Because segmentation targets are defined entirely by user-supplied annotations, the same pipeline applies to any visually consistent phenomenon in a camera field of view such as water surfaces, vegetation canopy, river ice, sediment, or engineered features such as staff gauges and snow depth markers. Users refine zero-shot performance through site-specific fine-tuning, with annotations generated using CVAT [@cvat2026] or SAGE (Segmentation and Annotation for Geospatial Ecohydrology; \autoref{fig:sage-interface}), a companion annotation tool that uses point-based prompts during label creation.

![The SAGE annotation interface: Segmentation and Annotation for Geospatial Ecohydrology, showing an annotated frame from the Platte River near Grand Island, NE (USGS 06770500). The two numbered regions are shown at full scale in \autoref{fig:sage-canvas} (annotation canvas) and \autoref{fig:sage-panel} (label and tool panel).\label{fig:sage-interface}](figures/figure07_sage_interface.png){ width=100% }

![Annotation canvas: The selected frame with completed masks overlaid at adjustable opacity, each class in its own color.\label{fig:sage-canvas}](figures/figure08_sage_annotation_canvas.png){ width=100% }

![Label and tool panel: The annotation schema, the masks on the current frame, the segmentation tools, and the COCO 1.0 export control.\label{fig:sage-panel}](figures/figure09_sage_label_and_tool_panel.png){ width=35% }

Annotations exported from SAGE feed directly into GRIME AI's training pipeline, closing the loop from raw imagery through annotation, fine-tuning, and inference without format conversion (\autoref{fig:sage-workflow}). SAM2 has been GRIME AI's primary foundation model; the software is under continuous development, and new model options are added as they mature. Segmentation training and inference currently also support SegFormer [@xie2021segformer], and, as experimental options, YOLO11 [@jocher2024yolo11] and a SegFormer-to-SAM2 cascade in which SegFormer is trained to supply the point prompts for a fine-tuned SAM2. Segmentation training supports leave-one-season-out (LOSO) cross-validation, withholding one meteorological season to assess temporal generalization at each site. Earlier studies used GRIME AI to extract image features to train machine learning models (e.g., random forest) to predict environmental variables such as stage and discharge [@chapman2024stage].

![SAGE annotation workflow: SAM2 proposes a mask from a point prompt (or the human annotator draws one freehand), and reviewed masks are exported in COCO 1.0 format for the GRIME AI training pipeline.\label{fig:sage-workflow}](figures/figure10_sage_annotation_workflow.png){ width=100% }

# Research impact statement

GRIME AI has been deployed and tested on high-performance research computing infrastructure at the University of Nebraska–Lincoln (UNL) and at Northern Arizona University (NAU). GRIME AI is also available to CyVerse users as an application on MESA (Multidisciplinary Environment for Scientific Advancement), an NSF-funded platform built on CyVerse infrastructure. In December 2026, GRIME AI and ground-based imagery were the subject of an invited talk at the AGU26 Annual Meeting [IN44A-03\; @stranzl2026agu26]. Development began in 2021, and the GitHub repository (<https://github.com/GRIME-Lab/GRIME-AI>) has been publicly maintained since 2022, with tagged releases, issue tracking, and a wiki. GRIME AI is maintained by its lead developer, John E. Stranzl Jr., who is committed to its long-term maintenance, with support from the GRIME Lab team.

Greenness index computation was verified against the PhenoCam GCC algorithm on synthetic solid-color test images, with near-perfect agreement [@stranzl2026featurevalidation].

In March 2026, GRIME AI served as the primary instructional tool for the Pixels to Enviro Patterns (PEP2026) workshop at UNL, a two-day hands-on training event attended by more than 50 researchers, educators, and students from 32 organizations spanning universities, K–12 schools, federal, state, tribal, and international agencies, industry, and nonprofits [@gilmore2026pepworkshop]. Workshop participants ran GRIME AI installed on personal devices or through Open OnDemand virtual desktops on high-performance computing infrastructure [@hudak2018open]. Beyond UNL, researchers at NAU have used GRIME AI to segment desert vegetation into more accurate ROIs for GCC calculation, and researchers at the University of Texas at Arlington have used it to segment water. GRIME AI was featured in three posters at AGU24, highlighting its end-to-end workflow, water segmentation for stream stage monitoring, and ecohydrological monitoring and student training [@gilmore2024water; @harner2024applications; @stranzl2024grime]. HydroShare deposits of triage, feature validation, and workshop datasets provide citable, versioned data records for reproducibility [@gilmore2026pepdata; @stranzl2026featurevalidation; @stranzl2026triagevalidation].

# AI usage disclosure

Claude Opus (Anthropic; versions 4.1, 4.5, 4.6, 4.7, 4.8, 5, and 5.5) was used beginning in fall 2025, after more than four years of development of an already substantial codebase developed primarily by a single developer. It was used for code refactoring, writing automated tests, and continuous integration configuration; for drafting and editing documentation; and for drafting and editing portions of this paper. We reviewed, edited, and validated all outputs. All quantitative claims in this paper are drawn from training reports, triage outputs, and feature extraction validation generated by the GRIME AI software, and annotation records generated by SAGE. Core architectural decisions, experimental design, and scientific interpretation were made by human authors.

# Acknowledgements

This material is based upon work supported by the National Science Foundation under Award No. 2411065. Any opinions, findings and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the National Science Foundation.

This material is based upon work supported by the U.S. Geological Survey under Grant/Cooperative Agreement No. G23AC00141-00. The views and conclusions contained in this document are those of the authors and should not be interpreted as representing the opinions or policies of the U.S. Geological Survey. Mention of trade names or commercial products does not constitute their endorsement by the U.S. Geological Survey.

J.E.S. was supported by a Daugherty Water for Food Global Institute Graduate Fellowship at the University of Nebraska.

The authors thank Christopher Terry, Jamila Bajelan, Dawson Kosmicki, Mackenzie Smith, Maggie Wells, Jahir Uddin, Pavan Guggilla, Christopher B. Coffey, Keegan Johnson, and Juan Sebastian Camacho Puerto for annotation, testing, and validation contributions. We thank Gildardo Sánchez-Ante for contributions to the earlier feature-analysis work that informed GRIME AI's feature extraction design. NEON, the PhenoCam Network, and USGS HIVIS are acknowledged for data access infrastructure.

# References
