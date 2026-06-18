# Real-Time Person Identification System

A hybrid computer vision pipeline combining a YOLOv5 detector for localization and a custom binary MobileNetV2 deep learning classifier for individual verification.

## Features
- **Real-Time Localization:** Utilizes a pretrained YOLOv5s network to dynamically track human regions within high-noise camera matrices.
- **Binary Face Verification:** Custom deep learning engine driven by MobileNetV2 utilizing a singular sigmoid output structure to distinguish between a target individual and unknown entities.
- **Environment Isolation:** Clean dependency scoping structure to prevent version drift across systems.

## Prerequisites
- Python 3.10 or Python 3.11
- Integrated or external USB Webcam device

## Step-by-Step Setup Guide

### 1. Initialize and Activate Virtual Environment
Open your terminal inside the project root directory (`D:\Person-Identification-System-main`) and execute:

```bash
# Create virtual environment
python -m venv env

# Activate environment (Windows PowerShell)
.\env\Scripts\Activate.ps1

# Alternative: Activate environment (Windows Command Prompt)
# .\env\Scripts\activate.bat