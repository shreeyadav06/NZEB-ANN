# Final Internship Presentation — Slide-by-Slide Content & Presenter Script

**Target Audience:** External / Internal Jury with zero prior background in the project.  
**Format:** Matches RV University B.Tech (H) Summer Internship Review 1 & Review 2 template.  
**Presenter Mode:** Single-speaker end-to-end walkthrough (10–12 minutes total).

---

## Slide 1: Title Slide

**Header:** School of Computer Science and Engineering  
**Logo:** RV University (Top Right)  

**Main Title Box:**  
**EVALUATING GENERALIZABILITY OF TRANSFER LEARNING ACROSS CLIMATE ZONES FOR NET ZERO ENERGY BUILDING (NZEB) PREDICTION**  

Summer Internship  
Program (B.Tech (H))  
**Final Presentation**

**Left Footer (Project Guide):**  
Prof. Shyam Mohan J S  
Assistant Professor  
School of Computer Science and Engineering  
RV University, Bangalore  

**Right Footer (Team Members):**  
1RUA24CSE0406 - Samyak Jain  
1RUA24CSE0436 - Shree Santosh Yadav  
1RUA24CSE0232 - M Vijay Snehan  

> **Speaker Script (~20 sec):**  
> "Good morning to the respected jury. I am [Your Name], presenting our B.Tech (H) Summer Internship research on *Evaluating Generalizability of Transfer Learning Across Climate Zones for Net Zero Energy Building Prediction*, guided by Prof. Shyam Mohan J S."

---

## Slide 2: Contents

1. Title and Problem Definition
2. Aim and Objectives
3. Introduction & Scope
4. Literature Survey
5. Requirement Specification
6. Dataset & Feature Engineering
7. Proposed Methodology & System Architecture
8. Implementation
9. Experimental Results & Analysis
10. Conclusion & Practical Impact
11. Future Work
12. References

> **Speaker Script (~10 sec):**  
> "Here is the roadmap for today's presentation: starting from the real-world problem we tackled, our methodology, implementation on cloud GPUs, key experimental findings, and practical impact."

---

## Slide 3: Title and Problem Definition

**TITLE:** EVALUATING GENERALIZABILITY OF TRANSFER LEARNING ACROSS CLIMATE ZONES FOR NET ZERO ENERGY BUILDING (NZEB) PREDICTION

* **What is an NZEB? (Context):** A Net Zero Energy Building generates as much renewable energy (e.g., solar) as it consumes annually. Accurate hourly electricity prediction is essential to schedule HVAC, batteries, and grid usage.
* **Problem ("Cold Start" & Climate Lock-In):**
  * Newly constructed NZEBs have **zero historical meter data**, making standard Machine Learning models fail during initial commissioning.
  * Models trained in one climate (e.g., hot desert) fail when deployed in another climate (e.g., freezing winters).
* **Limitations of Existing Systems:**
  * Standard ML/DL models require **6–12+ months** of building-specific historical data.
  * Physics-based simulators (EnergyPlus, TRNSYS) require granular structural blueprints and are slow and computationally expensive.
* **Novelty:**
  * Applying **layer-frozen Transfer Learning** to transfer learned energy patterns from a data-rich source climate to a data-scarce target climate, plus **mapping the exact "crossover point"** where Transfer Learning loses its advantage over training from scratch.

> **Speaker Script (~60 sec):**  
> "To explain this simply: imagine a brand-new smart building—a Net Zero Energy Building—that needs to predict how much electricity it will use next hour so it can manage solar panels and batteries. Normally, AI models need a full year of past electricity bills to learn how a building behaves. A brand-new building doesn't have that data—this is called the **cold-start problem**. Also, you can't just take an AI model trained in Arizona's desert and run it in New York's snow—that's **climate lock-in**. Our novelty is using **Transfer Learning**: we pre-train a neural network on a data-rich climate, freeze its core layers, and adapt only the final layer to a new climate using just a couple weeks of data—and we pinpoint the exact data threshold where switching back to normal training makes sense."

---

## Slide 4: Aim and Objectives

* **Aim:**  
  To develop, validate, and benchmark a climate-aware Transfer Learning framework that accurately predicts hourly building electricity consumption under severe data scarcity across distinct ASHRAE climate zones.

* **Objectives:**
  1. **Data Harmonization:** Process and encode 800k+ hourly operational records per site across three contrasting climates — Tempe (Zone 2B), Berkeley (Zone 3C), and Cornell (Zone 6A).
  2. **Baseline Modeling:** Design and train a 4-hidden-layer Artificial Neural Network (`[256, 128, 64, 32]`) from scratch using 5-Fold Cross-Validation.
  3. **Transfer Pipeline:** Freeze early feature-extraction layers (Layers 1–3) from the source climate and fine-tune Layer 4 + output head on the target climate.
  4. **Crossover Discovery:** Simulate building lifespans (`5%, 10%, 20%, 30%, 50%, 100%` data) across 3 random seeds to find the exact **crossover point** between Transfer Learning and Scratch training.

> **Speaker Script (~40 sec):**  
> "Our aim is straightforward: make energy prediction work from week two instead of year two. We broke this into four concrete objectives: first, cleaning and encoding real-world meter data from three extreme climates; second, building a baseline neural network from scratch; third, building our layer-frozen Transfer Learning pipeline; and fourth, running a controlled data-scarcity loop from 5% to 100% data to discover the exact crossover point."

---

## Slide 5: Introduction & Scope

* **Background:**  
  Buildings account for ~40% of global energy consumption. Smart grid stability and NZEB optimization depend on accurate short-term load forecasting.
* **Scope & Context:**
  * Uses real-world operational telemetry from **ASHRAE Great Energy Predictor III (GEPIII)** and **Building Data Genome Project 2 (BDGP2)**.
  * Predicts hourly electricity meter readings (**Meter 0**, in kWh) across three contrasting ASHRAE Standard 169 climate zones:
    * **Zone 2B (Hot-Arid):** Arizona State University, Tempe, AZ
    * **Zone 3C (Marine):** UC Berkeley, Berkeley, CA
    * **Zone 6A (Cold-Humid):** Cornell University, Ithaca, NY
* **Key Challenges Addressed:**
  * Processing massive hourly time-series (800k+ rows per site).
  * Handling heavily right-skewed electricity distributions and missing weather telemetry.
  * Preventing overfitting when training on extreme scarcity (only **5% data ≈ 2.5 weeks**).

> **Speaker Script (~45 sec):**  
> "Buildings use around 40% of global energy. Instead of using fake simulated data, we used real-world hourly electricity meter data from two major benchmarks: ASHRAE GEPIII and BDGP2. We deliberately chose three universities in completely different climates: Tempe in hot-arid Arizona, Berkeley in mild coastal California, and Cornell in freezing New York. Testing Tempe-to-Cornell is a maximum stress test because the weather patterns are opposites."

---

## Slide 6: Literature Survey

| Existing Methods | Limitations |
| :--- | :--- |
| Physics Simulators (EnergyPlus, TRNSYS) | Slow, computationally heavy, requires detailed blueprints |
| Classical ML & Deep ANNs / LSTMs | Require 6–12+ months of target data; fail at cold-start |
| Single-Zone AI Models | Climate-dependent; poor cross-region generalization |
| **Proposed Method** | **Climate-aware layer-frozen Transfer Learning with quantified crossover threshold** |

* **Summary:** Prior work uses AI surrogates to speed up simulations or LSTMs for single-building forecasting.
* **Research Gap:** Over 85% of studies evaluate single-city models [9], assuming abundant historical data. Existing Transfer Learning studies rarely quantify the **exact data-fraction crossover point** across opposite climate zones.
* **Justification:** Freezing lower neural network layers preserves general thermal/occupancy patterns while adapting only climate-specific sensitivity.

> **Speaker Script (~45 sec):**  
> "From our literature survey of 20 peer-reviewed papers, we found two clear patterns: physics simulators are accurate but too slow, while standard AI models assume you already have a year of data. Over 85% of studies only test within a single city. Nobody had mapped the exact percentage of target data where Transfer Learning stops beating a model trained from scratch across opposite climates. That is the exact gap our work fills."

---

## Slide 7: Requirement Specification

* **Software Requirements:**
  * **Language:** Python 3
  * **Deep Learning:** TensorFlow / Keras (4-layer Dense ANN, Adam optimizer, MSE loss)
  * **Data & ML:** Pandas, NumPy, Scikit-Learn (StandardScaler, KFold, metrics)
  * **Visualization:** Matplotlib, Seaborn
  * **Execution Environment:** Kaggle Notebooks (headless cloud execution)
* **Hardware Requirements:**
  * **Compute:** Kaggle Cloud GPUs (**Dual NVIDIA T4 GPUs**) for parallel training of 100+ models without local RAM/VRAM bottlenecks.
* **Dataset:**
  * **ASHRAE GEPIII** + **BDGP2** (real-world hourly electricity meter + weather metadata).

> **Speaker Script (~25 sec):**  
> "On the tech stack side, we built everything in Python using TensorFlow/Keras for deep learning, Pandas and Scikit-Learn for preprocessing and cross-validation, and ran our full experiment suite on Kaggle Cloud with Dual NVIDIA T4 GPUs to train over 100 models reproducibly."

---

## Slide 8: Dataset & Feature Engineering

* **Selected Experimental Domains (ASHRAE Standard 169):**

| Site ID | Location | ASHRAE Zone | Climate Type | Role |
| :---: | :--- | :---: | :--- | :--- |
| **Site 2** | ASU (Tempe, AZ) | **2B** | Hot-Arid (>42°C) | **Primary Source** |
| **Site 4** | UC Berkeley (CA) | **3C** | Marine (Mild) | **Secondary Domain** |
| **Site 15** | Cornell Univ. (NY) | **6A** | Cold-Humid (Sub-zero) | **Primary Target** |

* **Feature Engineering Pipeline:**
  1. **Logarithmic Target Transform:** $\tilde{y} = \ln(y + 1)$ to stabilize right-skewed kWh readings (inverted via $\hat{y} = \exp(\hat{\tilde{y}}) - 1$ for physical kWh evaluation).
  2. **Cyclical Time Encoding:** Sine/Cosine encoding for Hour ($K=24$), Day of Week ($K=7$), and Month ($K=12$) so `23:00` and `00:00` remain continuous.
  3. **Weather Imputation & Scaling:** Training-split median imputation for air temperature, dew point, wind speed, and pressure; `StandardScaler` on continuous features; one-hot encoding for building usage types.

> **Speaker Script (~45 sec):**  
> "Before feeding data to the neural network, we engineered three critical transformations. First, electricity usage is heavily skewed, so we apply a log transform `ln(y + 1)` to stabilize training, then convert predictions back to kilowatt-hours. Second, raw hours like 23 and 0 look far apart to a model, so we encode hour, day, and month using sine and cosine waves. Third, we impute missing weather values using training medians and standardize all continuous features."

---

## Slide 9: Proposed Methodology & System Architecture

**Visuals to Embed:**
* `results_v4/figures/System_Pipeline.png` (Left/Top)
* `results_v4/figures/ANN_Architecture.png` (Right/Bottom)

**3-Phase Experimental Pipeline:**
1. **Phase 1 — Baseline (Scratch ANN):**  
   Train a 4-hidden-layer ANN `[256, 128, 64, 32]` (ReLU, Adam, $\eta = 10^{-5}$, Batch Size 256) from scratch on the target climate using 5-Fold Cross-Validation.
2. **Phase 2 — Layer-Frozen Transfer Learning:**  
   Pre-train on Source Climate (Tempe, 2B). **Freeze Layers 1–3** (43,584 weights) to retain general building/diurnal physics. Fine-tune only **Layer 4 + Output** (2,081 weights, $\eta = 10^{-4}$) on Target Climate (Cornell, 6A).
3. **Phase 3 — Data Efficiency Loop:**  
   Restrict target training data to `{5%, 10%, 20%, 30%, 50%, 100%}` (where 5% ≈ 2.5 weeks) across **3 random seeds** (`42, 123, 456`) and compare Scratch vs. Transfer using $R^2$, RMSE (kWh), and MAPE.

> **Speaker Script (~60 sec):**  
> "These two diagrams show our exact architecture. On the left is our end-to-end pipeline; on the right is our 4-layer neural network: 256, 128, 64, and 32 neurons. Why freeze the first three layers? Because those layers learn universal building behaviors—like weekday vs. weekend occupancy and thermal inertia—which stay the same anywhere in the world. Only the last layer (32 neurons + output) is left trainable to adapt to the new city's weather. That locks 95.2% of the weights and leaves just ~2,000 parameters to fine-tune. Then we test both Scratch and Transfer at 5%, 10%, 20%, 30%, 50%, and 100% of target data."

---

## Slide 10: Implementation

* **Module 1 — Cloud Orchestration & Memory Optimization:**
  * Migrated full training pipeline to **Kaggle Cloud (Dual NVIDIA T4 GPUs)**.
  * Tuned batch size (`256`) and early stopping (`patience = 10`, max `50` epochs) to process **800k+ rows per site** without out-of-memory errors.
* **Module 2 — Data Efficiency & Scarcity Simulator:**
  * Automated iterative slicing of target data (`5%` to `100%`) to simulate a newly commissioned building's data accumulation over time.
* **Module 3 — Statistical Rigor & Edge Profiling:**
  * Executed all Scratch and Transfer runs across **3 random seeds (`42, 123, 456`)** and **5-Fold Cross-Validation** (100+ trained models).
  * Profiled edge deployment: freezing Layers 1–3 cuts trainable weights by **95.2%** (`43,584` frozen vs. `2,081` trainable), reduces training memory by **~70%**, and achieves **< 4.2 ms** inference latency.

> **Speaker Script (~45 sec):**  
> "To make sure our results were not a lucky fluke, we didn't just run one model—we built an automated experiment loop on Kaggle Dual T4 GPUs, training over 100 models across 5-fold cross-validation and 3 random seeds. We also measured deployment efficiency: because 95.2% of parameters are frozen, training memory drops by 70% and inference takes under 4.2 milliseconds, meaning even a lightweight on-site IoT gateway can fine-tune locally without cloud streaming."

---

## Slide 11: Experimental Results — Data Efficiency & Crossover Point

**Visual to Embed:** `results_v4/figures/Primary_Data_Efficiency.png`

**Cross-Climate Data Efficiency (Tempe 2B → Cornell 6A):**

| Target Data | Scratch $R^2$ | Transfer $R^2$ | Gain ($\Delta R^2$) | Transfer RMSE (kWh) |
| :---: | :---: | :---: | :---: | :---: |
| **5%** (~2.5 wks) | 0.8124 | **0.9936** | **+0.1812** | **14.18** *(vs. 77.19)* |
| **10%** | 0.9798 | **0.9955** | **+0.0157** | 11.79 |
| **20%** | 0.9958 | **0.9978** | **+0.0020** | 8.28 |
| **30% (Crossover)** | 0.9981 | **0.9984** | **+0.0003** | 7.00 |
| **50%** | **0.9992** | 0.9987 | -0.0005 | 6.21 |
| **100%** | **0.9998** | 0.9989 | -0.0009 | 5.92 |

* **Key Finding 1 (Cold-Start Solved):** At 5% data, Transfer Learning boosts $R^2$ from **0.8124 → 0.9936** and slashes RMSE by **81.6%** (**77.19 → 14.18 kWh**).
* **Key Finding 2 (Crossover Point at 30%):** Beyond **30%–50%** target data, Scratch training marginally overtakes Transfer because frozen source layers slightly cap flexibility when full data is abundant.

> **Speaker Script (~60 sec):**  
> "This graph is the core finding of our entire internship. Look at the far left—**5% data**, which is roughly 2.5 weeks of meter readings. A model trained from scratch struggles badly with an R² of 0.81 and an error of 77 kWh. Our Transfer Learning model jumps immediately to **0.9936 R²** and drops the error to **14.18 kWh**. Now follow the lines to the right: at **30% data**, the two lines meet—this is our **crossover point**. Beyond 30% to 50%, the Scratch model catches up and slightly beats Transfer Learning because it isn't constrained by frozen weights. This gives facility managers a clear rule: use Transfer Learning for the first few months, then switch to full retraining once you pass 30% data."

---

## Slide 12: Experimental Results — Convergence & Climate Matrix

**Visuals to Embed:**
* `results_v4/figures/Convergence_Plots.png` (Left)
* `results_v4/figures/Transferability_Heatmap.png` (Right)

* **Faster, Smoother Convergence (`Convergence_Plots.png`):**
  * Transfer Learning stabilizes in **8–12 epochs**, whereas Scratch models require **35–45 epochs** with high early variance.
  * Bypassing backpropagation through 80% of network depth cuts per-epoch wall-clock training time by **40%**.
* **Cross-Climate Generalization (`Transferability_Heatmap.png`):**
  * Tested across Zones **2B (Tempe)**, **3C (Berkeley)**, and **6A (Cornell)**.
  * Transfer accuracy correlates with climatic distance $d = |z_i - z_j|$:
    * **2B → 3C ($d=1$):** Highest transfer accuracy ($R^2 = 0.998$).
    * **3C → 6A ($d=3$) & 2B → 6A ($d=4$):** Consistently achieves $R^2 > 0.99$ after fine-tuning Layer 4.

> **Speaker Script (~45 sec):**  
> "Beyond accuracy, look at training speed on the left: the red Transfer Learning curve flattens out in just 8 to 12 epochs, while the blue Scratch curve takes 35 to 45 epochs and starts with huge error spikes—cutting training time per epoch by 40%. On the right, our heatmap across all three climates confirms that closer climates like Tempe-to-Berkeley transfer almost effortlessly at 0.998 R², while even maximum-distance transfers like Berkeley-to-Cornell stay above 0.99."

---

## Slide 13: Conclusion & Practical Impact

1. **Cold-Start Problem Solved:** Pre-trained weights from data-rich climates enable **$R^2 = 0.9936$** with just **5% (~2.5 weeks)** of target data, eliminating the 6–12 month commissioning delay.
2. **Actionable Operational Threshold:** Pinpointing the **30%–50% crossover point** gives engineers a concrete decision rule for when to transition from Transfer Learning to unconstrained Scratch retraining.
3. **Compute & Edge Efficiency:** Freezing Layers 1–3 locks 95.2% of parameters, cutting training latency by **40%** and memory by **~70%** for on-site IoT gateway deployment (`< 4.2 ms` inference).
4. **Research Deliverable:** Findings compiled into an IEEE-format conference manuscript (*Transfer Learning for Cross-Climate Building Energy Prediction*).

> **Speaker Script (~35 sec):**  
> "In conclusion, we proved that Transfer Learning solves the cold-start problem for newly built Net Zero buildings—reaching 99.36% accuracy in just two and a half weeks of data, converging 40% faster, and giving operators an exact 30% crossover rule for when to switch to scratch retraining. We also compiled these validated findings into an IEEE research paper."

---

## Slide 14: Future Work

1. **Dynamic Layer Unfreezing:** Gradually unfreeze Layers 1–3 as target data grows past 30% to eliminate the high-data crossover penalty.
2. **Sequential & Transformer Architectures:** Extend Transfer Learning to LSTMs, Temporal Convolutional Networks (TCNs), and Time-Series Transformers for multi-day weather anomalies.
3. **Cross-Building & Multi-Task Transfer:** Transfer across distinct building typologies (office → residential) and predict chilled water, steam, and peak HVAC loads concurrently.
4. **Live MPC / REST API Integration:** Deploy fine-tuned models via REST APIs for real-time Model Predictive Control (MPC) in operational NZEBs.

> **Speaker Script (~25 sec):**  
> "For future work, we plan to implement dynamic layer unfreezing so the model never suffers a penalty at 100% data, test sequence models like Transformers, expand to multi-meter HVAC prediction, and integrate with live building control APIs."

---

## Slide 15: References (Selected Key Citations)

[1] C. Miller et al., "The ASHRAE Great Energy Predictor III competition: Overview and results," *Sci. Technol. Built Environ.*, vol. 26, no. 8, pp. 1027–1047, 2020. `https://doi.org/10.1080/23744731.2020.1795514`  
[2] C. Miller et al., "The Building Data Genome Project 2, energy meter data from ASHRAE GEPIII," *Sci. Data*, vol. 7, no. 1, p. 368, 2020. `https://doi.org/10.1038/s41597-020-00712-x`  
[3] M. Ribeiro et al., "Transfer learning with seasonal and trend adjustment for cross-building energy forecasting," *Energy Build.*, vol. 165, pp. 352–363, 2018. `https://doi.org/10.1016/j.enbuild.2018.01.034`  
[4] C. Fan et al., "Statistical investigations of transfer learning-based methodology for short-term building energy predictions," *Appl. Energy*, vol. 262, p. 114499, 2020. `https://doi.org/10.1016/j.apenergy.2020.114499`  
[5] G. Pinto, Z. Wang, and A. Capozzoli, "Transfer learning for building energy systems: A review," *Adv. Appl. Energy*, vol. 5, p. 100084, 2022. `https://doi.org/10.1016/j.adapen.2022.100084`  
[6] H. Li et al., "Building thermal dynamics modeling with deep transfer learning using a large residential smart thermostat dataset," *Eng. Appl. Artif. Intell.*, vol. 128, p. 107701, 2024. `https://doi.org/10.1016/j.engappai.2023.107701`  
[7] Y. Zhang, Q. Meng, and J. Gao, "Transfer learning with deep neural networks for cross-regional building energy prediction," *Sustain. Cities Soc.*, vol. 80, p. 103789, 2022. `https://doi.org/10.1016/j.scs.2022.103789`  
[8] ASHRAE, "Standard 169-2021: Climatic Data for Building Design Standards," *ASHRAE*, Atlanta, GA, 2021. `https://www.ashrae.org`  

*(Full 20 verified references available in `research paper/paper_6page.tex`)*

---

## Slide 16: Thank You

**Thank You!**  
*Questions & Discussion*

---

## Quick Jury Q&A Cheat Sheet (For Viva Voce)

1. **Q: Why did Scratch slightly beat Transfer Learning at 50% and 100% data?**  
   **A:** Freezing Layers 1–3 locks 95.2% of weights to source-climate features. That prevents overfitting at 5–20% data, but slightly restricts flexibility when 100% of target data is available to train all weights freely.
2. **Q: Why did you choose Tempe (2B), Berkeley (3C), and Cornell (6A)?**  
   **A:** Maximum climatic contrast under ASHRAE Standard 169—from hot-arid (>42°C) to marine mild to sub-zero cold-humid—to stress-test generalization boundaries.
3. **Q: Why use an ANN `[256, 128, 64, 32]` instead of an LSTM?**  
   **A:** With sine/cosine cyclical time encoding + weather features, a feed-forward ANN captures hourly non-linear thermal dynamics with much lower edge latency (`< 4.2 ms`) and cleaner layer-freezing mechanics.
