Document Dewarping: A Localized Two-Stage Geometric Restoration Framework

This project implements a localized, patch-based deep learning framework to restore and flatten heavily warped or crumpled document images. By shifting from global page-level processing to a line-level approach, this system bypasses the VRAM bottlenecks of consumer-grade hardware while preserving high-frequency typographical details for OCR readiness.

🚀 Key Features

- Two-Stage Pipeline: Combines YOLOv8 Instance Segmentation for precise text-line localization with a custom U-Net for geometric restoration.
- Localized Processing: Processes documents at the text-line level ($1024 \times 128$) to maintain sharp character edges without aggressive downsampling.
- Real-World Alignment: Utilizes ORB feature matching and RANSAC-computed Homography to align real-world warped/flat image pairs for pixel-perfect training.
- Memory Optimized: Employs Automatic Mixed Precision (AMP) and Gradient Accumulation to enable high-resolution training on 6GB VRAM GPUs.

🛠️ System Architecture

### 1. Stage 1: Text Localization (YOLOv8-Seg)
The first stage acts as a targeting system. It identifies and extracts curved text lines from the distorted document as individual polygonal masks.
- Model: YOLOv8 Instance Segmentation.
- Metric: 0.900 mAP@0.5 (Bounding Box), 0.889 mAP@0.5 (Segmentation Mask).

### 2. Stage 2: Geometric Restoration (U-Net)
Extracted patches are fed into a symmetric U-Net with skip connections to be mathematically flattened.
- Dataset: 47,000+ augmented real-world text patches.
- Loss Functions: Combined $L_1$ Loss and Structural Similarity (SSIM) Loss.
- Metric: 21.02 dB PSNR, 0.6060 SSIM.

📊 Performance

The framework was evaluated on real-world document pairs, specifically targeting physical creases and non-rigid distortions.

| Stage | Metric | Value |
|---|---|---|
| YOLOv8 | Box Precision (mAP50) | 0.900 |
| YOLOv8 | Mask Precision (mAP50) | 0.889 |
| U-Net | Average PSNR | 21.02 dB |
| U-Net | Average SSIM | 0.6060 |

🔧 Installation & Usage

**Prerequisites**
- Python 3.10+
- NVIDIA GPU (6GB+ VRAM recommended)
- PyTorch & Ultralytics

**Quick Start**

Clone the repository:
```bash
git clone https://github.com/yourusername/document-dewarping.git
cd document-dewarping
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Run Inference:
Place your warped document in the input/ folder and run:
```bash
python main_inference.py --source input/warped_doc.jpg
```
