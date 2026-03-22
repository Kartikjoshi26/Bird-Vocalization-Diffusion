# BirdDiff: Multimodal Diffusion for Asian Avian Bioacoustics

This repository contains the implementation of a generative audio framework designed to address data scarcity in bioacoustics. Using a **DiffWave** backbone, the model synthesizes high-fidelity, 3-second bird vocalizations for 12 distinct Asian species to serve as data augmentation for conservation-focused ML pipelines.

---

## 🚀 Key Features

* **Architecture:** Conditional Diffusion Probabilistic Model (DiffWave) with bidirectional dilated convolutions.
* **Multimodal Conditioning:** Integrated MFCCs, Species IDs, and textual descriptions via **Cross-Attention**.
* **Preprocessing:** SNR enhancement using **Spectral Subtraction** and precision segmentation via **BirdNET-Analyzer**.
* **Species Focus:** Targeted 12 Asian bird species with a focus on long-tail data distributions.

---

## 🛠️ Technical Challenges & Solutions

* **VRAM Constraints:** Managed `CUDA Out of Memory` errors by implementing **Gradient Accumulation** (factor of 8) to simulate larger batch sizes (16) on a single 16GB GPU (Kaggle T4/P100).
* **Training Stability:** Mitigated `NaN` loss spikes and exploding gradients by implementing **Global Gradient Norm Clipping** and utilizing **Exponential Moving Average (EMA)** for smoother, more natural audio synthesis.
* **Evaluation & Metrics:** * Validated performance using **FAD (0.9136)** and **KAD (0.9488)**.
    * Conducted **Zero-shot species identification** tests using the BirdNET-Analyzer.

---<img width="720" height="494" alt="image" src="https://github.com/user-attachments/assets/b8662e18-52d4-4725-86d0-13c888b2c4f7" />


## 📊 Dataset & Pipeline

* **Source:** Curated from **Xeno-canto** and **Cornell Lab of Ornithology**.
* **Samples:** ~6,500 high-confidence 3-second segments extracted with a 93% confidence threshold.
* **Split:** **95/5 Stratified Train/Val split** to maximize learning in low-data regimes while maintaining class representation.
* **Augmentation:** Utilized 1.0–1.5s temporal sliding window overlaps.

---

## 📈 Future Work
* Implementing **DDIM Sampling** for faster inference (50-100 steps).
* Expanding conditioning to include specific **Call Types** (Song, Alarm, Flight) and geographical dialects.
* Exploring **Latent Diffusion Models (LDM)** to reduce high-dimensional waveform compute costs.
