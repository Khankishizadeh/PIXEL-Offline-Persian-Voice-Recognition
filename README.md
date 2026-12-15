
# PIXEL

## Offline Persian Keyword Spotting on STM32H750

**Project Documentation:** [PIXEL Project Report (PDF)](PIXEL_Project_Report.pdf)

An undergraduate engineering project exploring offline Persian voice-command recognition under the memory and computational constraints of a microcontroller.

> **Project Status:** In Progress  
> A compact DS-CNN model has been trained and evaluated on a PC using an experimental human speech dataset. Hardware integration, model optimization, and deployment to the STM32H750 are ongoing development goals.

---

## 1. Project Overview

PIXEL aims to bring offline Persian voice interaction to a resource-constrained embedded device.

The target platform is the **STM32H750VBT6**. The intended system receives speech through an **INMP441 digital microphone**, detects a wake word, identifies command-related keywords, combines those keywords into an actionable command, and provides feedback through a color OLED.

The central challenge is not simply recognizing a fixed list of words. The system should distinguish commands from ordinary conversation, handle different natural ways of expressing the same request, and avoid executing a command when the user says something negative.

For example, these two utterances should eventually express the same intended command:

- "PIXEL, draw a large yellow circle."
- "PIXEL, draw a circle and make it large and yellow."

However, this utterance must NOT turn on the light:

- "PIXEL, do not turn on the light."

The project therefore explores a compact keyword-spotting approach combined with a separate command-composition and validation layer.

Full natural-language understanding is a longer-term objective and has not yet been completed.

---

## 2. Core Requirements

1. **Wake-word gating:** No command should be executed unless "PIXEL" has first been detected.
2. **Keyword-based interpretation:** Identify meaningful keywords instead of memorizing every possible complete sentence.
3. **Flexible phrasing:** Map different sentence structures containing the same relevant keywords to the same intended action.
4. **Negation and rejection:** Negative or ambiguous commands must not accidentally trigger an action.
5. **Offline operation:** Run speech processing locally, without an internet connection or cloud speech-recognition service.
6. **Embedded constraints:** Fit the model and processing pipeline within the memory and computational limits of the target microcontroller.

---

## 3. Hardware Platform

| Component | Role |
|---|---|
| STM32H750VBT6 | Main microcontroller |
| INMP441 | Digital MEMS microphone |
| 0.95-inch Color OLED (SPI) | Visual feedback and user interface |
| W25Q64, 8 MB QSPI Flash | External memory |
| ST-Link | Programming and debugging |

### Hardware Photographs

**Prototype Assembly**

![PIXEL Prototype Assembly](docs/images/photo_5839021929296237357_y.jpg)

**STM32H750 Development Board**

![STM32H750 Development Board](docs/images/photo_6025938339082473082_y.jpg)

The OLED has been tested and its color output verified. QSPI communication has also been brought up and tested.

Audio has been captured through the INMP441 connected to the project hardware. A Python serial-recording utility was developed on the PC to receive audio data and save it as 16 kHz, 16-bit mono WAV files.

At the latest reported stage, the relay, PWM-controlled lamp, and buzzer were still planned hardware additions. The complete peripheral-control system has not yet been demonstrated as an integrated final product.

---

## 4. Intended Command Set

The initial keyword vocabulary contains 26 classes.

| Group | Keywords |
|---|---|
| Device and Control | `pixel`, `lamp`, `relay`, `on`, `off`, `status`, `clock`, `clear` |
| Shapes | `square`, `circle`, `triangle` |
| Size and Fill | `big`, `small`, `filled`, `hollow` |
| Drawing Style | `dotted` |
| Colors | `red`, `blue`, `yellow`, `green` |
| Media Control | `volume`, `up`, `down`, `mute`, `next`, `previous` |

The intended command interpreter defines default values so users do not need to specify every property:

- Shape size: Small
- Fill style: Hollow
- Color: Orange
- Line style: Continuous unless "dotted" is requested

These are command-interpreter design decisions, not evidence that the complete command interpreter is already implemented.

Other planned behaviors include displaying device status on the OLED, returning to a clock/standby screen after a command, controlling a lamp through PWM, controlling a relay, and controlling laptop media through a USB connection.

These features remain part of the planned system integration.

---

## 5. Dataset Development

### 5.1 Initial Collection

The first dataset was organized around 26 isolated keyword classes, with five repetitions per class in each recording set.

Human recordings were collected, and ElevenLabs-generated speech was also used during early experimentation to increase the amount of available audio.

The original collection effort included recordings from:

- Maysam
- Hasani
- Pariya
- Two separate recording sessions from Sajjad
- A planned recording set from the project developer

Some recordings, particularly the Sajjad material, had quality or segmentation problems and were not retained in the later controlled experiment.

### 5.2 Audio Preprocessing

A Python preprocessing script was developed with `pydub`.

Its pipeline included:

- Loading supported source formats such as WAV, MP3, M4A, OGG, and FLAC.
- Resampling to 16 kHz.
- Converting to mono, 16-bit audio.
- Applying a 100 Hz high-pass filter.
- Normalizing audio amplitude.
- Splitting recordings using silence detection.
- Padding or trimming each segment to 1,500 ms.
- Saving each keyword into its corresponding class folder.

The script searched several silence thresholds and selected the threshold that produced a segment count closest to the expected number of clips.

**An important limitation was identified:**

Matching the expected segment count does not prove that every segment contains the correct word.

If a word is missed or an extra segment is detected, sequential assignment can shift labels.

Successful automatic splitting must therefore not be treated as semantic verification.

Manual review and more robust alignment are still needed.

### 5.3 Dataset Audit and Controlled Human-Only Dataset

The initial mixed dataset was audited for:

- Class counts
- Speaker identifiers
- Duplicate audio
- Very quiet samples
- Activity near clip boundaries
- Missing or unexpected files

The audit exposed duplicate groups and other files requiring review.

For a more controlled experiment, all synthetic recordings were removed from the active training dataset.

The resulting human-only dataset contained:

| Property | Value |
|---|---|
| Human recording sets | 3 |
| Speakers | Hasani, Maysam, Pariya |
| Keyword classes | 26 |
| Recordings per class and speaker | 5 |
| Total WAV files | 390 |

The three recording sets did not share the same recording path:

- Hasani was recorded directly through the INMP441 connected to the project hardware.
- Maysam and Pariya supplied recordings through WhatsApp.

This difference may introduce a recording-domain mismatch due to microphone response, compression, noise processing, distance, and automatic gain control.

It is a plausible explanation for some performance differences, but it has not yet been isolated through a fully controlled experiment.

Some byte-identical duplicate files were found in the Pariya data. Duplicate samples were excluded from the training set in the repetition-based experiment.

### 5.4 Unknown Speech and Negative Commands

Two raw MP3 files containing non-target speech were retained during earlier dataset work.

They included ordinary words and phrases, but they do not represent every possible word a user might say.

This led to an important design decision:

An `unknown` class alone cannot guarantee rejection of every non-command utterance.

Wake-word gating, confidence/rejection logic, and command validation are also required.

The system must eventually distinguish:

- A keyword spoken without the wake word.
- A valid command after the wake word.
- A negative command, such as "PIXEL, do not turn on the light."
- Ordinary conversation that happens to contain a command-related word.

These are system-level requirements and remain under development.

---

## 6. Model Development and Experiments

The first compact model experiments used a **Depthwise Separable Convolutional Neural Network (DS-CNN)** with approximately **5,978 trainable parameters**.

The audio input was represented as a Log-Mel spectrogram with a shape of:

`148 × 40 × 1`

The experiments were conducted in Python with TensorFlow/Keras.

The following results are preliminary and were obtained from a small dataset.

### Experiment 1 — Early Mixed Human and Synthetic Dataset

Early speaker-held-out experiments using a mixture of human and synthetic recordings produced:

| Test Speaker | Accuracy |
|---|---:|
| Maysam | 20.77% (27/130) |
| Hasani | 4.62% (6/130) |

These results indicated that the initial dataset and training setup were not producing reliable generalization.

### Experiment 2 — Human-Only, Speaker-Held-Out Evaluation

After removing synthetic audio, one experiment used:

- Hasani for training
- Pariya for validation
- Maysam for testing

After extended training, the reported results were:

| Split | Accuracy |
|---|---:|
| Training | 64.62% |
| Validation | 6.19% |
| Test | 9.23% |

The large gap suggested poor generalization across recording sets and speakers.

The experiment also had very little training data: only one speaker's recordings were used for training.

### Experiment 3 — Train-Only Memorization Diagnostic

A separate diagnostic trained the model using Hasani's 130 samples and evaluated it on those same samples.

No validation or test data were used.

- Peak training-set accuracy: **92.31%**
- Final training-set accuracy: **91.54%**

This showed that the model could fit much of the small training set.

It did NOT demonstrate generalization to unseen recordings or speakers.

Two classes, `filled` and `clear`, were initially misclassified in this diagnostic.

The corresponding ten Hasani recordings were manually checked, and their spoken labels were confirmed as correct.

### Experiment 4 — Repetition-Based Split Across All Three Speakers

To increase speaker diversity in the training data, a different split was tested:

- Repetitions 1–4 from all three speakers were assigned to training.
- Repetition 5 from all three speakers was held out for testing.
- Exact duplicate files were excluded from the training set.

| Metric | Result |
|---|---:|
| Planned training samples | 312 |
| Training samples after duplicate filtering | 295 |
| Held-out test samples | 78 |
| Training accuracy | 91.19% |
| Test accuracy | 42.31% (33/78) |

Test performance differed by speaker:

| Speaker | Correct Test Samples | Accuracy |
|---|---:|---:|
| Hasani | 19/26 | 73.08% |
| Pariya | 8/26 | 30.77% |
| Maysam | 6/26 | 23.08% |

This experiment performed better than the earlier speaker-held-out test, but it answers a different question:

The model had already seen recordings from all three speakers during training.

It measures performance on held-out repetitions from familiar speakers, not generalization to entirely unseen people.

The results also reinforce the need for a consistent recording protocol.

Hasani's direct INMP441 recordings and the WhatsApp recordings from Pariya and Maysam are not acoustically equivalent.

---

## 7. Problems Encountered and Engineering Decisions

| Problem | Observation | Decision or Current Response |
|---|---|---|
| Limited internal memory | The target is a resource-constrained MCU. | Use external 8 MB QSPI flash as part of the memory strategy. |
| Fixed-sentence recognition | Users can express the same command in different ways. | Use keyword-based command composition rather than memorizing complete sentences. |
| Accidental execution without a wake word | Ordinary conversation may contain words such as lamp or circle. | Require "PIXEL" before accepting a command. |
| Negative commands | "Turn on the light" and "do not turn on the light" must not produce the same action. | Add a command-validation stage and collect negative examples. |
| Synthetic/real recording mismatch | Mixed-data experiments did not generalize reliably. | Remove synthetic audio for a controlled human-only experiment. |
| Different recording devices | Hasani used INMP441; Pariya and Maysam used WhatsApp. | Treat recording-domain mismatch as a hypothesis and move toward a shared recording setup. |
| Incorrect or shifted labels after splitting | A correct segment count does not guarantee correct word boundaries or labels. | Audit files and manually verify uncertain recordings; improve segmentation. |
| Duplicate audio | Some files were byte-identical copies. | Detect duplicates and exclude them from training. |
| Too few human speakers | Three recording sets are insufficient to establish robust speaker-independent performance. | Prepare a simpler recording sheet and collect more speakers using a consistent process. |
| TensorFlow GPU unavailable on native Windows | TensorFlow reported no available GPU on the current Windows installation. | Run current experiments on CPU and keep the environment reproducible. |

---

## 8. Current Data Collection Plan

A simplified two-page reading sheet has been prepared for the next collection round.

- **Page 1:** Three rounds of isolated keywords, with a different order in each round.
- **Page 2:** Natural Persian test sentences, including positive, negative, and wake-word-related examples.

The purpose of changing the protocol is to reduce participant fatigue and avoid encouraging people to repeat a word in exactly the same artificial way.

Colloquial forms are preferred when they reflect how people actually speak.

For example, using the Persian pronunciation "koochik" rather than the more formal "koochak."

The new recording sheet is a prepared protocol; its recordings have not yet been incorporated into the dataset.

The existing segmentation and labeling scripts must also be updated to match the new manifest before those recordings are processed.

For the next dataset iteration, the priority is to collect more independent human speakers using the same microphone and recording pipeline.

Natural full-sentence recordings will be kept separate from isolated keyword samples so that keyword training and sentence-level system testing are not mixed.

---

## 9. Development Environment

### Target Hardware

- STM32H750VBT6
- INMP441
- SPI Color OLED
- W25Q64 8 MB QSPI Flash
- ST-Link

### PC Environment Used for Model Experiments

| Component | Specification |
|---|---|
| Operating System | Windows 11 Home |
| CPU | Intel Core i7-10750H |
| RAM | 16 GB |
| GPU | NVIDIA GeForce GTX 1660 Ti, 6 GB |
| Python | 3.11.9 |
| TensorFlow | 2.21.0 |
| NumPy | 2.4.6 |
| scikit-learn | 1.9.1 |
| SciPy | 1.17.1 |
| pydub | 0.25.1 |
| pyserial | 3.5 |

TensorFlow 2.21.0 on native Windows did not expose a GPU device in the tested environment, so the reported training experiments ran on CPU.

---

## 10. Next Development Steps

1. Collect a larger and more diverse human dataset using the same INMP441-based recording path.
2. Update the segmentation and labeling scripts to follow the new recording manifest.
3. Verify sample labels and remove exact duplicates without creating train/test leakage.
4. Repeat both speaker-held-out and repetition-held-out evaluations.
5. Inspect per-class confusion and confidence scores rather than relying only on overall accuracy.
6. Evaluate noise, distance, speaking rate, and microphone-level variation.
7. Improve wake-word gating, unknown-speech rejection, and negative-command validation.
8. Optimize and convert the selected model for STM32 deployment, then measure actual memory use, latency, and inference performance on the target hardware.
9. Integrate the command interpreter with the OLED and planned peripherals.

---

## 11. Scope and Limitations

PIXEL is an ongoing undergraduate project.

The current DS-CNN results are preliminary experiments on a small dataset and must not be interpreted as final system accuracy.

At the latest reported stage:

- The OLED color output had been tested.
- QSPI communication had been tested.
- Audio capture through INMP441 had been demonstrated.
- A PC-side Python serial recorder had been used to save captured audio.
- A compact DS-CNN had been trained and evaluated on a PC.
- The new, simpler data collection protocol had been prepared.

The following remain future work:

- A larger, consistently recorded dataset.
- Robust wake-word and continuous-command handling.
- Reliable rejection of negative, ambiguous, and non-command speech.
- Full command interpretation and peripheral integration.
- Model conversion, optimization, and deployment on STM32H750.
- On-device measurements of latency, memory consumption, and recognition performance.

The project is being developed iteratively: dataset quality, model behavior, and embedded constraints are evaluated separately before combining them into the final offline voice-command system.

---

## 12. Recent Experimental Findings

The latest experiments revealed several important challenges in dataset quality and model generalization.

### 12.1 Recording Source Matters

One of the most important observations was the difference between audio recorded directly through the INMP441 microphone and audio received through messaging applications.

The Hasani recording set was captured directly using the microphone connected to the project hardware.

The Maysam and Pariya recordings were received through WhatsApp.

These different recording paths may introduce differences in:

- Microphone frequency response
- Audio compression
- Background noise
- Automatic gain control
- Recording distance
- Signal processing

This makes the datasets acoustically different, even when the same person speaks the same keyword.

The next experiments will prioritize direct microphone recordings using a consistent hardware and software pipeline.

### 12.2 Synthetic Speech Limitations

During early development, AI-generated speech from ElevenLabs was used to increase the dataset size.

However, the experiments did not demonstrate reliable improvements in generalization from mixing synthetic and real recordings.

Synthetic speech can differ from real microphone recordings in pronunciation, acoustic characteristics, noise patterns, and recording conditions.

Therefore, synthetic recordings were removed from the active controlled dataset to establish a human-only experimental baseline.

This does not prove that synthetic data is always unsuitable. It means that its usefulness for this particular project has not yet been established.

### 12.3 Dataset Quality Is More Important Than Raw Quantity

The experiments highlighted several important dataset problems:

- Incorrect segmentation can produce wrong labels.
- Duplicate audio can introduce data leakage.
- Different recording devices can create domain mismatch.
- A small number of speakers cannot establish reliable speaker-independent performance.
- High training accuracy does not necessarily mean good recognition on unseen audio.

These findings led to a more controlled approach to dataset collection and evaluation.

### 12.4 Changes in the Data Collection Strategy

A new simplified recording document has been prepared.

Its purpose is to:

- Make recording easier and less tiring for participants.
- Collect natural pronunciation rather than artificially repeated speech.
- Separate isolated keyword recordings from sentence-level testing.
- Include positive and negative command examples.
- Increase the number of real human speakers.
- Use a consistent recording pipeline.

### 12.5 Current Experimental Direction

The next stage focuses on building a larger human-only dataset recorded through the INMP441 microphone.

The dataset will be reviewed for duplicates, incorrect labels, segmentation errors, and recording inconsistencies before training.

Both speaker-independent and repetition-based evaluation strategies will be used to understand how well the model generalizes.

**Detailed Experimental Report:**

[Recent Challenges and Experimental Findings (PDF)](Recent_Challenges_and_Experimental_Findings.pdf)

---

## 13. Hardware Documentation and References

The following reference documents are included in this repository.

| Document | Description |
|---|---|
| [STM32H750VB Datasheet](docs/references/DS_stm32h750vb.pdf) | Microcontroller specifications and technical reference |
| [STM32H7XX-M Board Schematic](docs/references/original-schematic-STM32H7XX-M.pdf) | Development board schematic |
| [PIXEL Project Report](PIXEL_Project_Report.pdf) | Main project overview and technical documentation |
| [Recent Experimental Findings](Recent_Challenges_and_Experimental_Findings.pdf) | Recent challenges, dataset observations, and engineering decisions |

### Repository Structure

```text
PIXEL-Offline-Persian-Voice-Recognition/
│
├── docs/
│   ├── images/
│   │   ├── photo_5839021929296237357_y.jpg
│   │   └── photo_6025938339082473082_y.jpg
│   │
│   └── references/
│       ├── DS_stm32h750vb.pdf
│       └── original-schematic-STM32H7XX-M.pdf
│
├── PIXEL_Project_Report.pdf
├── Recent_Challenges_and_Experimental_Findings.pdf
└── README.md
```

---

## 14. Project Information

**Project:** PIXEL — Offline Persian Keyword Spotting on STM32H750

**Target Platform:** STM32H750VBT6

**Core Technologies:**

- TinyML
- Embedded AI
- Speech Processing
- Keyword Spotting
- Convolutional Neural Networks
- Depthwise Separable Convolution
- TensorFlow / Keras
- STM32 Embedded Development

**Project Status:** In Progress

**GitHub Repository:**

https://github.com/Khankishizadeh/PIXEL-Offline-Persian-Voice-Recognition

---

*PIXEL — Bringing Offline Persian Voice Interaction to Embedded Systems.*
