# Final Internship Project Write-Up (5 Marks)

**Title:** Evaluating Generalizability of Transfer Learning Across Climate Zones for Net Zero Energy Building (NZEB) Prediction  
**Team:** Samyak Jain (`1RUA24CSE0406`), Shree Santosh Yadav (`1RUA24CSE0436`), M Vijay Snehan (`1RUA24CSE0232`)  
**Guide:** Prof. Shyam Mohan J S, Assistant Professor, School of Computer Science and Engineering, RV University, Bengaluru

---

## 1. Problem Statement

Net Zero Energy Buildings (NZEBs) balance annual on-site renewable energy generation with building electricity demand. To schedule HVAC systems, battery storage, and grid interactions effectively, facility operators rely on accurate hourly electricity forecasting. However, conventional data-driven Machine Learning models face two critical deployment barriers:

1. **The Cold-Start Problem:** Newly constructed or retrofitted buildings lack the 6–12+ months of historical meter records needed to train deep neural networks from scratch. Training on only a few weeks of initial telemetry causes severe overfitting and poor seasonal generalization.
2. **Climate Lock-In:** Models trained in one geographical region fail when deployed in a contrasting climate (e.g., Hot-Arid to Cold-Humid), because shifts in ambient temperature, humidity, and solar irradiance alter the underlying load profile. Meanwhile, physics-based simulators (such as EnergyPlus and TRNSYS) require granular structural blueprints and are slow and computationally expensive.

---

## 2. Proposed Solution & Methodology

We developed and validated a **climate-aware, layer-frozen Transfer Learning framework** using real-world hourly electricity meter data (**Meter 0**, 800k+ rows per site) from the **ASHRAE Great Energy Predictor III (GEPIII)** and **Building Data Genome Project 2 (BDGP2)** benchmarks across three contrasting ASHRAE Standard 169 climate zones:
* **Site 2 — ASU (Tempe, AZ):** Zone 2B (Hot-Arid, Primary Source)
* **Site 4 — UC Berkeley (CA):** Zone 3C (Marine, Secondary Bridge)
* **Site 15 — Cornell Univ. (NY):** Zone 6A (Cold-Humid, Primary Target)

### Technical Pipeline
1. **Feature Engineering:** Applied logarithmic target scaling ($\ln(y + 1)$) to stabilize right-skewed kWh readings, orthogonal sine/cosine cyclical encoding for hour, day-of-week, and month, training-split median weather imputation, and feature standardization (`StandardScaler`).
2. **Layer-Frozen Transfer Architecture:** Built a 4-hidden-layer Artificial Neural Network (`[256, 128, 64, 32]`, ReLU, Adam, MSE). Pre-trained on the source climate (Tempe, 2B), then **froze Layers 1–3** (`43,584` weights = `95.2%` of parameters) to preserve universal diurnal occupancy and thermal-inertia representations, while fine-tuning only **Layer 4 and the output head** (`2,081` weights) on the target climate (Cornell, 6A).
3. **Data Efficiency & Validation:** Simulated building commissioning by restricting target training data to `{5%, 10%, 20%, 30%, 50%, 100%}` across **5-Fold Cross-Validation** and **3 random seeds** (`42, 123, 456`) on Kaggle Cloud Dual NVIDIA T4 GPUs.

### Key Results
* **Cold-Start Solved (5% Data ≈ 2.5 Weeks):** Transfer Learning achieved **$R^2 = 0.9936$** ($\text{RMSE} = 14.18\text{ kWh}$) compared to **$R^2 = 0.8124$** ($\text{RMSE} = 77.19\text{ kWh}$) for Scratch models — an **$81.6\%$ error reduction** ($\Delta R^2 = +0.1812$).
* **Empirical Crossover Point (30%–50% Data):** At `30%` target data, Scratch (`0.9981`) matches Transfer (`0.9984`). Beyond `30%–50%`, unconstrained Scratch training marginally outperforms frozen-layer Transfer (`0.9998` vs. `0.9989` at `100%`), giving operators a clear decision threshold for when to switch to full retraining.
* **Speed & Edge Efficiency:** Transfer Learning converges in **8–12 epochs** (vs. `35–45` for Scratch), cuts per-epoch training latency by **40%**, reduces training memory by **~70%**, and achieves **`< 4.2 ms`** inference latency for on-site IoT edge gateways.

---

## 3. Future Updates

1. **Dynamic Layer Unfreezing:** Implement gradual unfreezing of Layers 1–3 once target data exceeds the `30%` crossover threshold to eliminate the high-data capacity penalty.
2. **Sequence & Transformer Architectures:** Extend Transfer Learning to LSTMs, Temporal Convolutional Networks (TCNs), and Time-Series Transformers to capture multi-day extreme weather anomalies.
3. **Cross-Building & Multi-Task Prediction:** Generalize transfer across different building typologies (e.g., commercial office to residential) and predict chilled water, steam, and peak HVAC loads concurrently.
4. **Live MPC / REST API Integration:** Package the fine-tuned model behind a lightweight REST API for real-time Model Predictive Control (MPC) in operational Net-Zero facilities.
