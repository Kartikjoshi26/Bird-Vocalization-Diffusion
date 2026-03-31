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

---
## ** CLAP embeddings correlation ** :
 <img width="720" height="494" alt="image" src="https://github.com/user-attachments/assets/da189cc4-c5a5-4dc5-8776-97d050d0b71f" />

---
## ** FAD score ** :
  <img width="940" height="486" alt="image" src="https://github.com/user-attachments/assets/0948f207-1b11-41bf-91dd-fdb9e010c963" />

---
##  ** KAD score ** :
 <img width="940" height="581" alt="image" src="https://github.com/user-attachments/assets/7effd4db-046a-4a99-97a5-5b1dda115a54" />

---
## ** BirdNET Analyzer score ** :
<img width="868" height="434" alt="image" src="https://github.com/user-attachments/assets/1700873a-7784-40a1-a911-50885020efcd" />

---
 
## 📊 Dataset & Pipeline

* **Source:** Curated from **Xeno-canto** and **Cornell Lab of Ornithology**.
* **Samples:** ~6,500 high-confidence 3-second segments extracted with a 93% confidence threshold.
* **Split:** **95/5 Stratified Train/Val split** to maximize learning in low-data regimes while maintaining class representation.
* **Augmentation:** Utilized 1.0–1.5s temporal sliding window overlaps.

---

## 🛠️ Gnerated Samples

[Drive link](https://drive.google.com/drive/folders/1qA0hq85jyT8hduMtdsT3lJDmu0JR78FH?usp=drive_link)

---

## 📈 Future Work
* Implementing **DDIM Sampling** for faster inference (50-100 steps).
* Expanding conditioning to include specific **Call Types** (Song, Alarm, Flight) and geographical dialects.
* Exploring **Latent Diffusion Models (LDM)** to reduce high-dimensional waveform compute costs.
