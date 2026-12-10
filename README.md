---
title: Cancer Detector UI
emoji: 🩺
colorFrom: blue
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Simulated mammography cancer detection ML pipeline demo
---

# Mammography Cancer Detector

A high-fidelity demonstration of a machine learning pipeline for early detection, featuring Feature Extraction (HOG/GLCM/LBP), Weka-style modeling, and a responsive web service layer.

**Disclaimer:** This is a simulation for demonstration purposes only. It does not provide real medical diagnoses.

## Endpoints

- `GET /` — Web UI
- `POST /predict` — Accepts PNG/JPG, returns simulated prediction
- `GET /health` — Health check
- `GET /docs` — OpenAPI docs
