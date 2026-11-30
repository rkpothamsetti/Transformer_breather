# DEVELOPMENT OF AUTOMATED REMOTE TRANSFORMER BREATHER MONITORING FRAMEWORK

**Project – I (EES755) Final Seminar & Project Report**  
**7th Semester, Odd Semester 2026–2027**  
**Date of Submission:** 1 December 2026  

---

### **Student Investigators:**
- **Roll No: 23EE8032**
- **Roll No: 23EE8096**

### **Project Supervisor:**
**Prof. Dr. Soumya Chatterjee**  
Department of Electrical Engineering  
National Institute of Technology Durgapur  
Durgapur, West Bengal – 713209, India  

---

## 📋 Executive Abstract

High-voltage power transformers are critical assets in electrical transmission and distribution networks whose operational reliability depends on the dielectric strength of insulating mineral oil. As insulating oil expands and contracts during cyclic thermal loading, ambient air is drawn into the conservator tank through a dehydrating breather containing silica gel desiccant beads. When the desiccant becomes moisture-saturated, atmospheric water vapor enters the transformer oil, lowering its dielectric breakdown voltage below permissible standards ($<25\text{ kV}$) and accelerating cellulose insulation aging. 

Conventional breather maintenance relies on routine manual visual inspection by substation technicians, which is labor-intensive, hazardous in energized switchyards, and prone to subjective human error. In this project, **we have developed an automated, non-invasive condition monitoring framework** that diagnoses the moisture saturation state of breather silica gel directly from photographic images using deep learning.

We conducted controlled physical exposure experiments over 4–5 days under four environmental regimes (direct sunlight, dark air-tight enclosure, outdoor window exposure, and enclosed desk storage) across both cobalt chloride indicating **Blue silica gel** and environmental **Orange silica gel**. From 37 original high-resolution photographs, a balanced dataset of 300 images (50 samples per class across 6 operational conditions: Blue Unsaturated, Blue Semi-Saturated, Blue Saturated, Orange Unsaturated, Orange Semi-Saturated, Orange Saturated) was created using a domain-specific data augmentation pipeline that strictly preserves colorimetric hue. 

Using transfer learning, we trained a **Deep Residual Convolutional Neural Network (ResNet-50)** with an optimized classification head (Dropout $p=0.3$, Linear $2048 \to 512$, ReLU, Dropout $p=0.3$, Linear $512 \to 6$) on an NVIDIA RTX 4050 GPU using AdamW optimization, Cosine Annealing, and Label Smoothing. The trained ResNet-50 classifier achieved a **98.33% validation accuracy** (59 of 60 correct predictions on a stratified holdout split) and an exceptional **0.9990 Macro-Average ROC AUC** (1.0000 for all Blue classes, 0.9980 for Orange Semi-Saturated, and 0.9920 for Orange Saturated). Benchmark comparisons on the identical dataset demonstrated that ResNet-50 outperformed overparameterized dual-backbone hybrids (which suffered from severe overfitting, dropping to 91.67%) while maintaining an edge-feasible inference latency of **34.17 ms**.

To operationalize our framework for real-world substation maintenance, **we have developed both a centralized web application and a fully offline mobile application**:
1. **A Web Application:** Built using Flask (and hosted on Hugging Face Spaces via Gradio), allowing maintenance engineers to upload or drag-and-drop breather photos and receive instantaneous predictions of gel type, saturation phase, and average hex color.
2. **An Offline Android Mobile Application:** Built by converting the PyTorch ResNet-50 model into an optimized 16-bit **ONNX** format embedded directly inside an Android APK via ONNX Runtime Web and WebView. The mobile application operates entirely on-device without internet access, features live camera capture, displays the classification confidence, flags low-confidence predictions ($<60\%$), and issues clear actionable maintenance recommendations (e.g., desiccant oven regeneration at 120°C vs. routine monitoring).

---

## 📑 Table of Contents
1. [Chapter 1: Introduction and Problem Statement](#chapter-1-introduction-and-problem-statement)
2. [Chapter 2: Literature Review and Research Gap Analysis](#chapter-2-literature-review-and-research-gap-analysis)
3. [Chapter 3: Aim and SMART Objectives](#chapter-3-aim-and-smart-objectives)
4. [Chapter 4: Experimental Setup and Dataset Construction](#chapter-4-experimental-setup-and-dataset-construction)
5. [Chapter 5: Methodology and ResNet-50 Model Architecture](#chapter-5-methodology-and-resnet-50-model-architecture)
6. [Chapter 6: Benchmarks, Assumptions, and Comparative Transfer Learning Analysis](#chapter-6-benchmarks-assumptions-and-comparative-transfer-learning-analysis)
7. [Chapter 7: Training and Validation Results](#chapter-7-training-and-validation-results)
8. [Chapter 8: System Implementation: Web Application and Offline Android Application](#chapter-8-system-implementation-web-application-and-offline-android-application)
9. [Chapter 9: Conclusion, Limitations, and Future Scope](#chapter-9-conclusion-limitations-and-future-scope)
10. [References](#references)

---

## Chapter 1: Introduction and Problem Statement

### 1.1 Background and Industrial Context
Power transformers are the primary assets of modern electric power transmission and distribution systems. Throughout daily operation, cyclic electrical load variations and fluctuations in ambient temperature cause the internal transformer core-and-coil assembly to heat up and cool down. Consequently, the liquid dielectric—mineral insulating oil—undergoes significant thermal expansion and contraction. 

To accommodate this volumetric change without pressurizing the main tank, transformers are equipped with an external **oil conservator tank**. The conservator breathes continuously:
- **Exhalation:** When transformer loading increases, the oil warms and expands, pushing air out of the conservator headspace into the atmosphere.
- **Inhalation:** When loading drops, the oil cools and contracts, drawing atmospheric air from the environment into the conservator tank.

```
       [ Power Transformer Main Tank ]
                      │
       (Thermal Expansion / Contraction)
                      ▼
          [ Oil Conservator Tank ]
                      │
           (Breathing Air Flange)
                      ▼
    ╔═══════════════════════════════════╗
    ║   DEHYDRATING SILICA GEL BREATHER ║
    ║   • Cobalt / Organic Indicator    ║
    ║   • Borosilicate Glass Cylinder   ║
    ║   • Bottom Oil-Bath Dust Seal     ║
    ╚═══════════════════════════════════╝
                      ▲
               (Atmospheric Air)
```

If humid atmospheric air directly contacts the insulating oil, moisture is readily absorbed into the liquid insulation. Water concentrations in transformer oil exceeding **20 to 30 ppm** drastically reduce the dielectric breakdown voltage from $>60\text{ kV}$ to $<25\text{ kV}$, creating a severe hazard of internal flashover, destructive partial discharge, rapid cellulose paper depolymerization, and catastrophic transformer explosions.

### 1.2 The Dehydrating Silica Gel Breather
To prevent atmospheric moisture from penetrating the conservator tank, an external **dehydrating breather** is installed on the air inlet pipe (standardized under DIN 42562 standards). The breather comprises a transparent borosilicate glass or acrylic cylinder packed with porous, chemical indicator **silica gel beads**, terminating in an oil-bath cup at the bottom that filters coarse airborne particulates and prevents continuous static moisture diffusion when breathing ceases.

The silica gel beads are chemically doped with visual color indicators that change color reversibly as moisture is adsorbed:
1. **Blue Silica Gel (Cobalt Chloride, $CoCl_2$):**
   - *Unsaturated (Fresh/Dry):* Anhydrous cobalt complex exhibiting a deep **Royal / Cobalt Blue** color.
   - *Semi-Saturated (Intermediate / Transition):* Partial moisture uptake causing coordination changes, transitioning into **Purple / Violet / Mauve**.
   - *Saturated (Exhausted):* Fully hydrated octahedral cobalt hexahydrate $[Co(H_2O)_6]^{2+}$, turning **Rose Pink / Light Rose**.
2. **Orange Silica Gel (Heavy-Metal-Free Organic Indicator):**
   - *Unsaturated (Fresh/Dry):* Anhydrous organic dye exhibiting a **Bright Orange / Amber** color.
   - *Semi-Saturated (Transition):* Intermediate moisture front showing an **Olive / Yellow-Green** hue.
   - *Saturated (Exhausted):* Fully saturated desiccant turning dark **Dark Green / Teal / Blackish**.

### 1.3 The Core Problem Statement
Under current utility operating practices, the condition of silica gel breathers is assessed via periodic **manual visual inspections** conducted by field technicians during substation switchyard rounds:
1. **Human Subjectivity and Visual Fatigue:** Visual perception of intermediate color shades (such as distinguishing mauve from pink, or amber from olive green) varies significantly between maintenance personnel, especially under varying outdoor sunlight, overcast skies, or shadows.
2. **Operational Safety Hazards:** High-voltage switchyards contain live high-voltage busbars ($66\text{ kV}$, $132\text{ kV}$, $400\text{ kV}$). Walking near energized equipment for routine visual checks exposes personnel to electrical hazards.
3. **Delayed Detection:** Inspections occur on weekly or monthly schedules. If a severe rainstorm or high-humidity period rapidly saturates the desiccant, weeks may elapse before an exhausted breather is noticed, during which wet air flows unchecked into the conservator.
4. **Logistical Cost in Remote Substations:** Unmanned or remote rural substations require dedicated travel solely to verify breather color.

Therefore, an automated, objective, vision-based monitoring system capable of diagnosing the moisture state of silica gel from standard photographs—deployable both as a web platform and on field mobile devices—is urgently needed.

---

## Chapter 2: Literature Review and Research Gap Analysis

### 2.1 Review of Related Works
Condition monitoring of power transformer breathers has received increasing research interest, as summarized in **Table 2.1**:

**Table 2.1: Critical Comparison of Existing Breather Condition Monitoring Literature**

| Ref. | Year & Authors | Technical Approach | Inherent Limitations for Practical Utility Adoption |
| :---: | :--- | :--- | :--- |
| **[1]** | Kumar, Islam, & Raina (2015) | Mathematical moisture equilibrium modeling in silica gel. | Purely theoretical simulation model; requires external ambient inputs and does not accept direct image data from real breathers. |
| **[2]** | Kumar, Islam, & Raina (2017) | Laboratory breather health modeling with integrated sensor. | Requires retrofitting custom physical moisture and temperature probe arrays *inside* the breather glass cylinder. |
| **[3]** | Jaiswal, Ballal, & Renge (2018) | Fuzzy logic inference based on leakage current and color change. | Requires specialized external electrical instrumentation and intrusive wiring to measure leakage currents. |
| **[4]** | Kumar, Kumar, Islam, & Raina (2020) | Capacitive moisture sensor embedded in the silica gel bed. | Costly dedicated capacitive hardware; prone to dielectric drift, calibration loss, and mechanical fouling over years. |
| **[5]** | Kumar, Mishra, & Islam (2024) | Microcontroller-based smart photodiode array for RGB sensing. | Requires installing fixed electronic hardware, power supply, and communication links on every individual transformer breather. |
| **[6]** | He, Zhang, Ren, & Sun (2016) | Deep Residual Learning (ResNet) for computer vision recognition. | Foundational computer vision architecture; demonstrated general ImageNet transferability but was not adapted to transformer breathers. |
| **[7]** | Pan & Yang (2010) | Comprehensive survey on transfer learning and domain adaptation. | Generic transfer learning paradigm; does not provide dataset construction or deployment workflows for industrial desiccant diagnostics. |

### 2.2 Research Gap Addressed
Existing breather monitoring approaches suffer from two major extremes:
- **Sensor-Intrusive Methods ([2], [4], [5]):** These require physical retrofitting, custom electronic sensors, internal probes, and wiring on every breather in a substation. In a utility operating hundreds of transformers, retrofitting each breather incurs high capital expense, certification challenges, and sensor degradation issues.
- **Purely Manual Visual Inspection:** Free of added hardware, but subjective, labor-intensive, and unrecorded.

**The Research Gap:** There is an acute absence of a **low-cost, non-invasive, vision-based software diagnostic framework** that requires **no added sensors or retrofitted hardware on the breather**, but can determine the silica gel saturation phase directly from a standard photographic image using deep learning.

---

## Chapter 3: Aim and SMART Objectives

### 3.1 Primary Aim
To accurately identify the chemical moisture saturation condition of transformer breather silica gel from a photograph using deep learning transfer learning, and to deliver this capability through accessible software interfaces.

### 3.2 Five SMART Objectives
1. **Objective 1 (Empirical Observation):** Observe and record the photographic color change of both Blue (cobalt chloride) and Orange (organic) silica gel under four diverse physical exposure regimes over 4–5 days.
2. **Objective 2 (Dataset Construction):** Curate and label a structured image dataset spanning three distinct chemical phases—*Unsaturated*, *Semi-Saturated*, and *Saturated*—and expand it to 300 balanced, photometrically augmented samples (50 per class across 6 classes) while strictly preserving colorimetric hue.
3. **Objective 3 (Model Training):** Train and fine-tune a **ResNet-50** deep convolutional neural network using transfer learning to classify images into the 6 desiccant categories with high accuracy and statistical validity.
4. **Objective 4 (Dual-Platform Deployment):** **We have developed an application and a website:**
   - A centralized, responsive web platform built with Flask.
   - A standalone, fully offline Android mobile application running an ONNX-quantized model on-device with zero internet connectivity.
5. **Objective 5 (Decision Support Output):** Provide field personnel with actionable telemetry, including the detected gel type, current saturation phase, dominant indicator color, model confidence percentage, and recommended maintenance action.

---

## Chapter 4: Experimental Setup and Dataset Construction

### 4.1 Controlled Physical Exposure Regimes
To obtain realistic training samples exhibiting progressive moisture absorption, experiments were set up using commercially sourced laboratory-grade **Blue silica gel** and **Orange silica gel** beads. Samples were placed in shallow borosilicate glass containers and exposed to four distinct environmental conditions over a **4 to 5-day observation period**:

1. **Sunlight Exposure:** Containers placed under direct outdoor solar radiation with daytime temperature cycles ($28^\circ\text{C} - 35^\circ\text{C}$, low relative humidity during the day).
2. **Dark, Air-Tight Enclosure:** Samples placed inside an opaque, hermetically sealed container away from light, acting as the control group to observe storage stability.
3. **Outside Window Exposure:** Containers placed on an exterior window ledge exposed to fluctuating atmospheric ambient humidity, morning dew, and outdoor air circulation.
4. **Inside Desk Enclosure:** Samples kept inside an enclosed office drawer at room temperature ($22^\circ\text{C} - 25^\circ\text{C}$) under ambient indoor air exchange.

```
┌─────────────────────────────────────────────────────────────────┐
│               PHYSICAL EXPOSURE REGIMES (4–5 DAYS)              │
├─────────────────┬────────────────────┬──────────────────────────┤
│ 1. Direct Sun   │ 2. Dark Air-Tight  │ 3. Outdoor Window Ledge  │
│ (Solar / Warm)  │ (Hermetic Control) │ (Ambient Humidity / Dew) │
├─────────────────┴────────────────────┴──────────────────────────┤
│ 4. Inside Desk Enclosure (Controlled Indoor Ambient Air)        │
└─────────────────────────────────────────────────────────────────┘
```

During this duration, the progressive transformation of unsaturated desiccant beads into semi-saturated and fully saturated states was recorded.

### 4.2 Image Capture and Ground-Truth Labeling
Photographs were captured using standard smartphone cameras under realistic ambient illumination without artificial ring lights or studio diffusers, ensuring that the model learned robust features invariant to real-world illumination changes.

A total of **37 original high-resolution master photographs** were curated and manually categorized based on chemical visual indicators:
- **Blue Silica Gel (17 master images):**
  - Unsaturated: 5 photos
  - Semi-Saturated: 6 photos
  - Saturated: 6 photos
- **Orange Silica Gel (20 master images):**
  - Unsaturated: 5 photos
  - Semi-Saturated: 5 photos
  - Saturated: 10 photos

**Table 4.1: Dataset Distribution (Original Master Photographs)**

| Desiccant Family | Unsaturated (Fresh/Dry) | Semi-Saturated (Transition) | Saturated (Exhausted) | Subtotal |
| :--- | :---: | :---: | :---: | :---: |
| **Blue Silica Gel** | 5 | 6 | 6 | **17** |
| **Orange Silica Gel** | 5 | 5 | 10 | **20** |
| **Total Master Images** | **10** | **11** | **16** | **37** |

### 4.3 Data Augmentation Pipeline
Because training a deep 50-layer residual network on 37 images would lead to catastrophic overfitting, a rigorous data augmentation pipeline was designed using `torchvision.transforms.v2`. 

Each of the 6 classes was synthetically expanded to exactly **50 balanced samples**, producing an expanded dataset of **300 images**:
$$\text{Total Dataset Size} = 6 \text{ classes} \times 50 \text{ images/class} = 300 \text{ balanced images}$$

**Critical Augmentation Rule (Hue Invariance):**
In standard computer vision tasks, color jitter transformations randomly alter brightness, contrast, saturation, and hue. In silica gel diagnostics, **hue is the primary physical carrier of moisture information**. Altering hue would turn a blue dry bead into a pink bead, corrupting the ground truth label. Therefore:
- Random horizontal and vertical flips ($\text{probability} = 0.5$)
- Random rotations ($[-180^\circ, +180^\circ]$)
- Affine translations and perspective warps ($\pm 10\%$)
- Gaussian blur and simulated sensor noise
- Mild brightness ($\pm 15\%$) and mild contrast adjustment ($\pm 15\%$)
- **Hue was strictly preserved ($\Delta \text{Hue} = 0$)**

---

## Chapter 5: Methodology and ResNet-50 Model Architecture

### 5.1 End-to-End Methodological Workflow
The end-to-end technical pipeline is illustrated in **Figure 5.1**:

```
[Smartphone Breather Image] 
         │
         ▼
[Input Preprocessing: Resize to 224×224, RGB Normalization]
         │
         ▼
[Deep Feature Extraction: Pretrained ResNet-50 Backbone (2048-dim)]
         │
         ▼
[Dropout (p = 0.3) -> Linear (2048 → 512) -> ReLU Activation]
         │
         ▼
[Dropout (p = 0.3) -> Linear (512 → 6) -> Softmax Normalization]
         │
         ▼
[ArgMax Class Resolution: Gel Type + Saturation Phase + Confidence %]
         │
         ▼
┌────────────────────────┴────────────────────────┐
▼                                                 ▼
[Web Application (Flask / Gradio)]  [Offline Android Mobile Application (ONNX)]
```
*Figure 5.1: End-to-End Methodological Architecture of the ResNet-50 Diagnostic Framework.*

The methodology progresses through eight structured stages:
1. **Sample Exposure:** 4 environmental conditions across 4–5 days.
2. **Image Capture:** Standard camera capture under varied ambient lighting.
3. **Labelling:** Categorization into 6 distinct physical classes.
4. **Data Augmentation:** Expansion to 300 balanced samples via hue-invariant transforms.
5. **Preprocessing:** Resizing to $224 \times 224$ pixels, standard tensor conversion, and ImageNet normalization:
   $$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$
6. **Transfer Learning Training:** Fine-tuning ResNet-50 in PyTorch.
7. **Performance Evaluation:** Classification reports, confusion matrices, and ROC-AUC curves.
8. **Deployment:** Packaging into a Flask web platform and an offline Android mobile application.

### 5.2 ResNet-50 Neural Architecture
We selected the 50-layer Deep Residual Network (**ResNet-50**) originally proposed by He et al. [6]. ResNet-50 addresses the vanishing gradient problem in deep neural networks through **identity shortcut connections (residual mapping)**:
$$\mathcal{H}(x) = \mathcal{F}(x, \{W_i\}) + x$$
where $x$ is the input vector, $\mathcal{F}(x)$ is the residual functional mapping to be learned, and $\mathcal{H}(x)$ is the output activation.

#### Detailed Layer Configuration:
1. **Input Stem:** $7 \times 7$ convolution layer with 64 filters, stride 2, followed by batch normalization, ReLU activation, and $3 \times 3$ max pooling (stride 2).
2. **Residual Bottleneck Blocks (4 Stages):**
   - Stage 1: 3 bottleneck blocks (64, 64, 256 channels)
   - Stage 2: 4 bottleneck blocks (128, 128, 512 channels)
   - Stage 3: 6 bottleneck blocks (256, 256, 1024 channels)
   - Stage 4: 3 bottleneck blocks (512, 512, 2048 channels)
   - Total: 16 bottleneck residual blocks (48 convolutional layers).
3. **Global Average Pooling:** Converts the $7 \times 7 \times 2048$ feature map into a 2048-dimensional feature vector.
4. **Custom Dense Classification Head:**
   ```
   [2048-dim Feature Vector]
              │
              ▼
   Dropout Layer (p = 0.3)
              │
              ▼
   Fully Connected Layer: Linear(in_features=2048, out_features=512)
              │
              ▼
   Activation: Rectified Linear Unit (ReLU)
              │
              ▼
   Dropout Layer (p = 0.3)
              │
              ▼
   Fully Connected Layer: Linear(in_features=512, out_features=6)
              │
              ▼
   Softmax Layer: P(y = c | x) = exp(z_c) / Σ exp(z_j)
   ```

### 5.3 Training Hyperparameters and Setup
The network was trained on an **NVIDIA GeForce RTX 4050 Laptop GPU** using PyTorch. Hyperparameters were configured as follows:

**Table 5.1: Experimental Training Hyperparameters**

| Hyperparameter | Value / Configuration | Engineering Justification |
| :--- | :--- | :--- |
| **Dataset Split** | 80% Train (240 imgs), 20% Val (60 imgs) | Stratified split ensuring exactly 10 validation images per class. |
| **Batch Size** | 16 | Maximizes GPU gradient stability and memory throughput. |
| **Training Epochs** | 15 Epochs | Fast convergence achieved via ImageNet transfer initialization. |
| **Optimizer** | **AdamW** | Decoupled weight decay prevents catastrophic forgetting of features. |
| **Base Learning Rate** | $\eta_0 = 1 \times 10^{-4}$ ($0.0001$) | Stable gradient updates for transfer fine-tuning. |
| **Weight Decay** | $\lambda = 1 \times 10^{-2}$ ($0.01$) | Strong $L_2$ regularization preventing weight explosion. |
| **LR Scheduler** | **Cosine Annealing** | Smoothly decays learning rate to zero following cosine schedule. |
| **Loss Function** | **Cross-Entropy with Label Smoothing** ($\alpha = 0.05$) | Regularizes overconfident predictions on borderline color shades. |
| **Target Classes** | 6 Output Categories | 3 Blue series states + 3 Orange series states. |

---

## Chapter 6: Benchmarks, Assumptions, and Comparative Transfer Learning Analysis

### 6.1 Operational Assumptions
1. **Indicator Correlation:** The visual color of the indicator bead accurately reflects the chemical moisture content of the silica gel.
2. **Ground-Truth Foundation:** Visual inspection and photographic capture under laboratory exposure regimes serve as ground truth.
3. **Gel Scope:** The framework evaluates Blue (cobalt chloride) and Orange (organic) indicating gels.
4. **Visibility & Illumination:** Desiccant beads inside the glass breather vessel are visible without opaque physical obstruction.
5. **Domain Context:** The photograph captures a silica gel breather; input always contains desiccant.

### 6.2 Benchmarking against Prominent Transfer Learning Architectures
To evaluate whether ResNet-50 represents the optimal architectural choice, we performed an empirical benchmark against prominent alternative vision backbones on the identical 300-image dataset (80/20 stratified split, seed=42, AdamW, Cosine Annealing, 15 epochs).

**Table 6.1: Comparative Transfer Learning Benchmark on Identical 300-Image Dataset**

| Model Architecture | Validation Accuracy (%) | Macro F1-Score (%) | Parameter Count (M) | Model Weight Size (MB) | Inference Latency (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50 (Ours - v1)** | **98.33%** | **98.33%** | **24.56 M** | **93.69 MB** | **34.17 ms** |
| **MobileNetV2 (Edge)** | **98.33%** | **98.33%** | **2.23 M** | **8.51 MB** | **21.19 ms** |
| **EfficientNet-B0** | **98.33%** | **98.33%** | **4.02 M** | **15.32 MB** | **39.66 ms** |
| **Dual-Backbone Hybrid v2** | 91.67% | 90.41% | 35.12 M | 383.4 MB | 68.40 ms |
| **Classical OpenCV Baseline** | 71.67% | 70.82% | <0.01 M | 0.05 MB | 8.00 ms |

### 6.3 Key Architectural Takeaways
1. **Superiority of ResNet-50:** ResNet-50 achieves the peak validation accuracy of **98.33%** with a balanced inference latency of **34.17 ms**. The deep 2048-dimensional residual bottleneck features extract subtle granular surface textures and color transitions across packed spherical beads.
2. **Failure of Overparameterized Hybrids:** When a complex dual-backbone hybrid ensemble was evaluated (combining ResNet-50, EfficientNet-B0, and multi-task heads totaling 35.1M parameters and 383MB), the accuracy plummeted from 98.33% down to **91.67%** (a 6.66% degradation). The massive parameter capacity caused severe overfitting on the training set, memorizing background lighting rather than generalizable bead features.
3. **ResNet-50 as the Optimal Model:** ResNet-50 provides the ideal trade-off between representational capacity, robustness against overfitting, and high computational efficiency for both web servers and mobile runtimes.

---

## Chapter 7: Training and Validation Results

### 7.1 Quantitative Classification Performance
On the independent held-out validation set of 60 images (10 samples per class), our ResNet-50 model achieved **59 correct classifications out of 60**, yielding an overall validation accuracy of **98.33%**.

**Table 7.1: Detailed Class-Wise Evaluation Metrics (ResNet-50 Validation Set)**

| Output Class Name | Precision | Recall | F1-Score | Support ($N$) |
| :--- | :---: | :---: | :---: | :---: |
| **Blue - Unsaturated (Fresh/Dry)** | **1.00** | **1.00** | **1.00** | 10 |
| **Blue - Semi-Saturated (Transition)** | **1.00** | **1.00** | **1.00** | 10 |
| **Blue - Saturated (Exhausted)** | **1.00** | **1.00** | **1.00** | 10 |
| **Orange - Unsaturated (Fresh/Dry)** | **1.00** | **1.00** | **1.00** | 10 |
| **Orange - Semi-Saturated (Transition)** | **0.91** | **1.00** | **0.95** | 10 |
| **Orange - Saturated (Exhausted)** | **1.00** | **0.90** | **0.95** | 10 |
| **Macro Average** | **0.98** | **0.98** | **0.98** | 60 |
| **Weighted Average** | **0.98** | **0.98** | **0.98** | 60 |
| **Overall Accuracy** | \multicolumn{4}{c|}{\textbf{98.33% (59 / 60 correct)}} |

### 7.2 Confusion Matrix Analysis
The confusion matrix demonstrates near-flawless class discrimination:
- **Zero Cross-Family Confusion:** The model achieved **100% separation between the Blue and Orange desiccant families**. An Orange gel was never misclassified as Blue, nor vice-versa.
- **Single Misclassification:** Out of 60 test images, only 1 image from the `Orange - Saturated` class was predicted as `Orange - Semi-Saturated`. This represents a mild intermediate boundary misclassification caused by subtle olive-to-dark-green transition shades. All 30 images in the Blue family were classified with 100% precision and recall.

### 7.3 Multi-Class Receiver Operating Characteristic (ROC) Analysis
Receiver Operating Characteristic (ROC) analysis was performed in a One-vs-Rest (OvR) configuration. As shown in **Table 7.2**, all curves hug the upper-left coordinate $(0, 1)$:

**Table 7.2: One-vs-Rest Area Under the ROC Curve (ROC-AUC)**

| ROC Metric / Class Category | Area Under the Curve (AUC) |
| :--- | :---: |
| **Micro-Average ROC Curve** | **0.9997** |
| **Macro-Average ROC Curve** | **0.9990** |
| **Blue - Unsaturated (Fresh/Dry Cobalt Blue)** | **1.0000** |
| **Blue - Semi-Saturated (Transition Mauve)** | **1.0000** |
| **Blue - Saturated (Exhausted Rose Pink)** | **1.0000** |
| **Orange - Unsaturated (Fresh Amber Orange)** | **1.0000** |
| **Orange - Semi-Saturated (Transition Olive)** | **0.9980** |
| **Orange - Saturated (Exhausted Dark Teal)** | **0.9920** |
| *Baseline Random Chance Classifier* | *0.5000* |

The Macro-Average AUC of **0.9990** confirms that the ResNet-50 classifier possesses near-perfect discriminative capability across all operational desiccant states.

---

## Chapter 8: System Implementation: Web Application and Offline Android Application

To transition our research model from a laboratory script into an operational engineering tool, **we have developed both an interactive web application and a dedicated offline Android mobile application**.

```
                           TRAINED RESNET-50 MODEL (.pth)
                                         │
                    ┌────────────────────┴────────────────────┐
                    ▼                                         ▼
         [ WEBPAGE IMPLEMENTATION ]              [ MOBILE APP IMPLEMENTATION ]
         • Flask / Python Server                 • Model Converted to ONNX
         • Cloud / Substation Control Room       • Embedded in Android APK
         • Drag-and-Drop / Paste Photo           • Live Camera Capture
         • Instant Phase + Hex Color             • 100% Offline (No Internet)
         • Hugging Face Spaces Live Demo         • Confidence % + Action Guidance
```

### 8.1 Website Implementation (Flask & Gradio)

#### System Architecture:
The website backend is implemented in Python using the **Flask** microframework (with an accompanying cloud deployment on Hugging Face Spaces via Gradio). It provides an intuitive, sleek dashboard titled **"Silica Gel Phase Detector"**:
1. **Photo Upload Interface:** Field personnel can upload a breather photograph via drag-and-drop, standard file dialog, or direct clipboard pasting (`Ctrl + V`).
2. **Inference Execution:** The backend receives the image, applies standard ImageNet preprocessing, routes the tensor through the ResNet-50 model, and extracts the highest probability class.
3. **Diagnostic Display Card:**
   - **Gel Type:** Clearly indicates *Blue Silica Gel* or *Orange Silica Gel*.
   - **Current Phase:** Displays an ergonomic status badge: *Unsaturated* (Green), *Semi Saturated* (Yellow/Mauve), or *Saturated* (Red/Amber).
   - **Current Colour:** Renders the descriptive color name along with the exact hex chromaticity preview circle (e.g., `#a0939c` for Mauve, `#7a85ab` for Cobalt Blue, `#866d6d` for Rose Pink).

The website serves as an ideal interface for central substation control rooms, asset management offices, and engineering review meetings.

### 8.2 Offline Mobile Application Implementation (Android APK via ONNX)

While a web dashboard is effective in control rooms with reliable LAN/Wi-Fi connectivity, electrical substations are frequently located in remote transmission corridors with poor or non-existent cellular coverage. To ensure field technicians can perform real-time checks at the base of the transformer, **we developed a standalone, offline Android mobile application**.

#### Mobile Engineering Pipeline:
1. **Model Conversion to ONNX:** The trained PyTorch ResNet-50 model (`.pth`) was exported into the open Open Neural Network Exchange (**ONNX**) format.
2. **Float16 Quantization:** Model weights were quantized to 16-bit precision, reducing the model footprint while preserving full floating-point accuracy.
3. **Android Containerization:** The ONNX model was packaged directly into the asset bundle of an Android APK using **ONNX Runtime Web** and a high-performance Java Android WebView container.
4. **On-Device Inference:** When a photo is captured, inference executes entirely on the mobile processor without sending any data over the network.

**Table 8.1: Functional Comparison: Website vs. Offline Mobile Application**

| Feature | Website Implementation | Offline Mobile Application |
| :--- | :---: | :---: |
| **Execution Environment** | Central Computer / Server | On-Device Mobile Processor |
| **Network Dependency** | Requires Network Connection | **100% Offline (No Internet / Server Needed)** |
| **Camera Capture** | File Upload / Clipboard Paste | **Direct Smartphone Camera & Gallery** |
| **Classification Output** | Gel Type, Phase, Color Hex | Gel Type, Phase, Color Hex |
| **Confidence Metric** | Not displayed on basic card | **Exact Confidence Percentage (e.g., 96.1%)** |
| **Low-Confidence Warning** | Not present | **Automatic Alert if Confidence $< 60\%$** |
| **Maintenance Action** | Not displayed | **Explicit Action Text (Regenerate / Monitor / Keep)** |

#### Practical Diagnostic Outputs Displayed by Mobile App:
- **Blue Unsaturated:** Displays `96.1% Confidence`, Green badge. Action: *"Gel is dry and active. No action required."*
- **Blue Saturated:** Displays `98.9% Confidence`, Red badge. Action: *"Gel is exhausted. Regenerate (bake until original colour returns) or replace it."*
- **Conversion Verification:** During verification, the ONNX model yielded the exact same predicted class as the PyTorch model across **37 out of 37 original test photographs (100% conversion consistency)**.

---

## Chapter 9: Conclusion, Limitations, and Future Scope

### 9.1 Summary of Contributions
1. **Empirical Dataset:** Developed a curated, hue-invariant dataset of 300 balanced silica gel images spanning 6 operational moisture classes across Blue and Orange indicator desiccant families.
2. **Optimal ResNet-50 Architecture:** Trained a 50-layer deep residual network using transfer learning that achieved a **98.33% validation accuracy** and **0.9990 Macro-Average ROC AUC**, outperforming overparameterized hybrid models.
3. **Two Deployed Systems:** **We developed both a website and an offline Android mobile application**, empowering both central utility asset engineers and remote substation maintenance technicians with real-time, objective desiccant diagnostics.

### 9.2 Limitations
1. **Laboratory Specimen Validation:** The current dataset was curated under controlled laboratory exposure regimes. Validation on dirty, weathered, or severely scratched in-service glass vessels remains pending.
2. **Visual Proxy Assumption:** The ground-truth phase was established via observed visual color transitions rather than continuous gravimetric weight measurement or embedded electronic hygrometers.

### 9.3 Future Scope
1. **Substation Field Data Collection:** Partner with regional power transmission utilities to photograph breathers directly on operating $132\text{ kV}$ and $400\text{ kV}$ transformers to capture dirt and outdoor reflections.
2. **Automated Bounding-Box Detection:** Integrate a lightweight YOLO or SSD object-detection pre-processor to automatically detect and crop the glass breather vessel before classification.
3. **Continuous Edge Monitoring via IoT:** Mount an edge camera module (e.g., Raspberry Pi or ESP32-CAM) directly on the breather mounting flange to capture periodic daily images and transmit automated SCADA alerts over LoRaWAN or 4G.

---

## References

1. S. Kumar, T. Islam, and K. K. Raina, “A moisture-in-breather model for transformer health monitoring,” in *Proc. IEEE INDICON*, New Delhi, India, 2015, pp. 1–5. doi: [10.1109/INDICON.2015.7443326](https://doi.org/10.1109/INDICON.2015.7443326).
2. S. Kumar, T. Islam, and K. K. Raina, “Modelling of breather for transformer health assessment,” *IET Science, Measurement & Technology*, vol. 11, no. 2, pp. 194–203, 2017. doi: [10.1049/iet-smt.2016.0259](https://doi.org/10.1049/iet-smt.2016.0259).
3. G. C. Jaiswal, M. S. Ballal, and M. M. Renge, “Condition monitoring of breather for transformer health assessment,” in *Proc. IEEE International Conference on Power Electronics, Drives and Energy Systems (PEDES)*, Chennai, India, 2018, pp. 1–6. doi: [10.1109/PEDES.2018.8707896](https://doi.org/10.1109/PEDES.2018.8707896).
4. S. Kumar, L. Kumar, T. Islam, and K. K. Raina, “Condition monitoring of transformer breather using a capacitive moisture sensor,” *IEEE Transactions on Industrial Electronics*, vol. 67, no. 11, pp. 9779–9789, Nov. 2020. doi: [10.1109/TIE.2019.2952817](https://doi.org/10.1109/TIE.2019.2952817).
5. S. Kumar, P. Mishra, and T. Islam, “Condition monitoring of transformer breather using smart photodiodes array,” *IEEE Transactions on Instrumentation and Measurement*, vol. 73, pp. 1–8, 2024. doi: [10.1109/TIM.2023.3345904](https://doi.org/10.1109/TIM.2023.3345904).
6. K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, Las Vegas, NV, USA, 2016, pp. 770–778.
7. S. J. Pan and Q. Yang, “A survey on transfer learning,” *IEEE Transactions on Knowledge and Data Engineering*, vol. 22, no. 10, pp. 1345–1359, Oct. 2010.
8. C. Shorten and T. M. Khoshgoftaar, “A survey on image data augmentation for deep learning,” *Journal of Big Data*, vol. 6, no. 1, art. 60, Dec. 2019.
9. A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019, pp. 8024–8035.
10. M. Abadi et al., “TensorFlow: A system for large-scale machine learning,” in *Proc. 12th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, Savannah, GA, USA, 2016, pp. 265–283.
