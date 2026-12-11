# SDVIFusion: Visible-Only Infrared-Visible Image Fusion for Scalable Downstream Tasks
 This paper has been accpeted by AAAI 2027 [[arxiv](https://arxiv.org/abs/2612.12813)]

<div align=center>
 <img src="https://github.com/harukiv/SDVIFusion/blob/main/overview.png" width="90%">
 <p><em>Overview of the proposed SDVIFusion framework.</em></p>
</div>

🔍 Overview

SDVIFusion is a visible-only infrared-visible image fusion framework designed for missing infrared scenarios and scalable downstream task adaptation.

The framework consists of two main components:

Semantic Graph-guided Pseudo-infrared Fusion (SGPF): Infers region-aware pseudo-infrared features from visible images through semantic graph reasoning and generates the base fused image.

Downstream-task Continual Fusion Adaptation (DCFA): Incorporates task-specific requirements into the fusion process through continual learning, enabling adaptation to different downstream tasks with limited additional parameters.

##  Environment
- Python >= 3.8
- PyTorch == 1.8.1 is recommended
- opencv-python == 4.13.0.92
- tqdm
- mmcv-full == 1.2.7
- fvcore == 0.1.5


##  Test
- **SGPF fusion weights:** The pretrained fusion weights are dataset-specific and are used for the basic visible-infrared image fusion process in SGPF. Please select the corresponding weights according to the dataset used for testing.
- **DCFA adapter weights:** The provided adapter weights are used for DCFA-based downstream task adaptation and are specifically designed for the three supported tasks: semantic segmentation (SEG), salient object detection (SOD), and object detection (OD). These weights are only applicable to the corresponding three tasks.

All the model weights will be uploaded successively to [Google Drive Link](https://drive.google.com/drive/folders/10MDt1wdUspynrMCl16u-0eepValm86yp)
