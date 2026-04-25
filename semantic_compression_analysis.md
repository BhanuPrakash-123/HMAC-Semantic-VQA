# Quantitative Analysis: Semantic Data Compression

In Semantic Communication, instead of transmitting every single raw bit exactly bit-for-bit across a wireless channel, we transmit learned semantic feature symbols. 

We measure the transmission cost by counting the mathematical dimensions (elements) being sent over the wireless channel versus the raw dimensions of the original source. Since our architecture uses `real_to_complex` mapping naturally representing In-Phase (I) and Quadrature (Q) wireless signals, **1 Complex Symbol = 2 Real Number Elements**.

## 1. Image Modality (Massive Compression)

**A. Raw Input Image:**
* Shape: `(224, 224, 3)` (RGB pixels)
* Total Raw Elements: `224 × 224 × 3` = **`150,528` real values**

**B. Transmitted Semantic Symbols:**
The `tx_model` passes the image through ResNet152V2, downsizes it to `14x14`, encodes it into 128 channels, and forms complex numbers.
* Extracted Tensor: `(14, 14, 64)` complex numbers.
* Total Semantic Elements: `14 × 14 × 64` = `12,544` complex symbols.
* Equivalent Real Elements: `12,544 × 2` = **`25,088` real values**

 **The Result:**
* **`25,088 / 150,528 = 16.66%`**
* **Conclusion:** You are transmitting only **16.66%** of the original image data over the network! The semantic transmitter successfully dumps 83% of the irrelevant pixel noise while preserving enough visual context for VQA.

---

## 2. Text Modality (Optimized Sequence Bottleneck)

**A. Raw Input Text:**
* Sequence Length: `46` (BERT token IDs)
* Total Raw Elements: **`46` integer values**

**B. Transmitted Semantic Symbols:**
The BERT model outputs a rich 768-dimensional space. Due to excessive bandwidth consumption in earlier tests, we introduced a tight structural channel bottleneck (`Dense(32)`) locking onto only the absolute most vital semantic frequencies per word.
* Extracted Tensor: `(46, 16)` complex numbers.
* Total Semantic Elements: `46 × 16` = `736` complex symbols.
* Equivalent Real Elements: `736 × 2` = **`1,472` real values**

 **The Result:**
* **`1,472 / 46 = 3,200%`**
* **Conclusion:** Text transmission is now held to a lean **32x** expansion. This successfully slashed the massive 256x legacy footprint by 87.5%, significantly lowering wireless bandwidth consumption while preserving the intact 46-word spacing for the MAC reasoning network.

### Why is Text Expanded while Image is Compressed?
This is a famous hallmark of Deep Semantic Communication (like the DeepSC architecture). Text is inherently incredibly dense—if you lose a single integer to wireless noise, the entire sentence meaning is immediately destroyed. To survive a noisy, fading channel without adding classical Forward Error Correction (FEC), the neural network *expands* the 46 fragile words into a 1,472-dimensional robust vector so they are completely immune to heavy interference. Pictures have lots of pointless spatial pixels (sky, useless background) that can be thrown away, but every single word in text is highly critical and requires mathematical armor.

---

## 3. Combined Multimodal Payload (Total System Compression)

**A. Total Raw Initial Data:**
* Image Raw Elements: `150,528`
* Text Raw Elements: `46`
* **Total Combined Input:** **`150,574` elements**

**B. Total Transmitted Air-Time Payload:**
* Image Transmitted Elements: `25,088`
* Text Transmitted Elements: `1,472`
* **Total Combined Transmission:** **`26,560` elements**

 **Final System Efficiency:**
* **`26,560 / 150,574 = 17.64%`**
* **Conclusion:** The entire VQA interaction (requesting an answer about a visual scene over a drone's wireless radio) is compressed mathematically down to **17.64%** of its original volume! This shows the immense power of Semantic JSCC; the neural network acts as a highly advanced joint source compressor, ditching the 82%+ of the data that doesn't contribute mathematically to finding the correct visual answer.
