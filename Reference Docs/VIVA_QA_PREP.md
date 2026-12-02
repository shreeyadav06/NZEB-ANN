# Final Presentation — Viva Voce Q&A Cheat Sheet

**How to use:** Easy, natural English with all exact technical numbers kept intact.

---

### 1. Why did you use an ANN `[256, 128, 64, 32]` instead of an LSTM or XGBoost?
* **Answer:** Because we already turned time (`hour, day, month`) into sine and cosine waves and paired them with hourly weather data, a 4-layer feed-forward ANN (`[256, 128, 64, 32]`) learns hourly energy patterns accurately without needing slow LSTM sequence loops. An ANN also makes it very clean to freeze specific layers during Transfer Learning, and it predicts in **`< 4.2 ms`** per hour, which is fast enough for small on-site IoT devices. *(LSTMs and Transformers are planned in Future Work for multi-day heatwaves or cold snaps.)*

### 2. Why freeze Layers 1–3 and only fine-tune Layer 4?
* **Answer:** The first three layers (`256, 128, 64` neurons) learn basic building behavior that stays the same in every city—like weekday vs. weekend office schedules and how a building slowly heats up or cools down. By freezing Layers 1–3, we lock **`43,584` weights (`95.2%` of the model)** and only train **`2,081` weights** in Layer 4 (`32` neurons) + the output layer. This stops the model from overfitting when we only have `5%` (`~2.5 weeks`) of new building data, and also cuts training memory by **`~70%`** and per-epoch time by **`40%`**.

### 3. Why did Scratch slightly beat Transfer Learning at `50%` and `100%` data?
* **Answer:** Locking `95.2%` of the weights is a huge help when data is tiny (`5%–20%`), because it prevents wild guessing. However, once `50%–100%` of the new building's data is available, those locked weights slightly restrict the model from adjusting every single neuron to the new climate (`R² = 0.9989` for Transfer vs `0.9998` for Scratch at `100%`). That tiny `0.0009` difference is why we see the **crossover point at `30%` data**.

### 4. If you switch to Scratch at `30%`, what is the point of Transfer Learning?
* **Answer:** A brand-new Net Zero building cannot wait **4 to 6 months** (`30%–50%` of a year) just to turn on smart AC, heating, and battery scheduling. Transfer Learning solves Months `0–4` immediately—giving **`R² = 0.9936` (`14.18 kWh` RMSE)** at just `5%` data (`~2.5 weeks`), whereas Scratch fails badly (`R² = 0.8124`, `77.19 kWh` error). Switching to Scratch at `30%` is just an optional step if operators want that last `0.1%` accuracy polish.

### 5. Which pre-trained model did you transfer from? (ResNet? BERT?)
* **Answer:** We did not use ResNet, BERT, or any external model—those are built for images and text, not building electricity tables. Instead, we built and trained our own 4-layer ANN (`[256, 128, 64, 32]`) from scratch on **`100%` of Site 2 (Tempe, Arizona)** data, and then transferred those learned weights to the target building in New York.

### 6. Why did you choose Tempe (2B), Berkeley (3C), and Cornell (6A)?
* **Answer:** Using ASHRAE Standard 169 climate zones and BDGP2 metadata, we picked three real university campuses with maximum weather contrast: **Tempe** is hot desert (`>42°C`, Zone 2B), **Berkeley** is mild coastal (Zone 3C), and **Cornell** has freezing winters (`sub-zero`, Zone 6A). Going from Tempe to Cornell gives an ordinal climate distance of **`d = 4`**, making it the hardest possible cross-climate stress test.

### 7. Why use `ln(y + 1)` and sine/cosine encoding?
* **Answer:** Real electricity meter readings (`Meter 0`, kWh) have huge spikes and are heavily skewed, so `ln(y + 1)` smooths the numbers for stable training (and we convert predictions back to real kWh using `exp(ŷ) - 1`). For time, raw numbers like hour `23` and hour `0` look far apart to a neural network, so sine/cosine encoding turns time into a smooth circle where `11 PM` and `midnight` sit right next to each other.

### 8. How do you know the `30%` crossover isn't a random fluke?
* **Answer:** We tested every data percentage (`5%, 10%, 20%, 30%, 50%, 100%`) using **5-Fold Cross-Validation** across **3 different random seeds (`42, 123, 456`)** on Kaggle Dual NVIDIA T4 GPUs. That is over **100 trained models** in total, and the crossover consistently appeared between `30%` and `50%` across all runs.

### 9. What happens at `0%` data (Zero-Shot)?
* **Answer:** At `0%` data (no fine-tuning at all), a model trained only in hot Arizona does not know how New York buildings behave in freezing winter heating loads. Giving the model just **`5%` (`~2.5 weeks`)** of New York data to fine-tune Layer 4 fixes that gap immediately, jumping accuracy to **`R² = 0.9936`**.

### 10. What are your main limitations & future improvements?
* **Answer:**
  1. **Dynamic Layer Unfreezing:** Gradually unlock Layers 1–3 once target data crosses `30%`, so Transfer Learning matches Scratch even at `100%` data.
  2. **Sequence Models:** Test Temporal Convolutional Networks (TCNs), LSTMs, and Time-Series Transformers to handle multi-day extreme weather events.
  3. **Multi-Task & Live Control:** Expand from electricity (`Meter 0`) to chilled water, steam, and peak HVAC loads, and connect to live REST APIs for real-time Model Predictive Control (MPC).
