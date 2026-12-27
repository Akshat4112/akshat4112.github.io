---
title: "Research"
description: "Selected research by Akshat Gupta across computer vision, knowledge-guided generation, speech representations and interpretable NLP."
---

My research explores how machine learning systems represent information, make predictions and can be evaluated. These projects span published work, academic research and exploratory prototypes; the maturity of each is indicated below.

## GlyphNet

**Published research · AAAI AICS 2023 · Computer vision**

I co-authored a study that treats visually similar web domains as an image classification problem. GlyphNet uses a convolutional network with channel and spatial attention to distinguish rendered domain images. The original paper reports 0.93 AUC in its own experimental setting; the separately rendered public dataset is not a new reproduction of that result.

![Original GlyphNet CNN architecture and attention modules](/publications/architecture.png)

*Original architecture figure from the GlyphNet research.*

[Publication and results](/publications/glyphnet/) · [Paper](https://arxiv.org/abs/2306.10392) · [Code](https://github.com/Akshat4112/Glyphnet) · [Dataset](https://huggingface.co/datasets/Akshat4112/Glyphnet)

## KGGLDM

**Master's thesis · Knowledge graphs and generative AI**

My master's thesis at the University of Stuttgart investigated how knowledge-graph embeddings can condition latent diffusion models. The objective was to guide image generation using conceptual relationships and combinations of requested attributes, rather than evaluating image appearance alone. The thesis examined both image quality and attribute consistency.

![Conceptual KGGLDM workflow from knowledge graph to embeddings, conditioned diffusion and generated image](/projects/research/kggldm-concept.svg)

*Illustration of the public thesis description; not an experimental result.*

[Official university thesis page](https://www.ki.uni-stuttgart.de/departments/ac/teaching/student-theses/KGGLDM--Knowledge-Graph-Guided-Diffusion-Models-for-advanced-learning/)

## SpeakerDiff

**Research prototype · Speech representations**

I explored generating synthetic speaker representations with a diffusion model. The public implementation uses a timestep-conditioned multilayer perceptron to denoise 64-dimensional embeddings. It is an exploratory embedding-generation project, not a fully validated voice-conversion or anonymisation system. Measuring speaker privacy and intelligibility remains a separate evaluation task.

![Conceptual SpeakerDiff workflow from noise through a timestep-conditioned model to a synthetic speaker embedding](/projects/research/speakerdiff-concept.svg)

*Conceptual illustration based on the public repository; not a benchmark or audio result.*

[Code and experiments](https://github.com/Akshat4112/speaker-diffusion) · [Article on speaker anonymisation](/posts/speaker-anonymization/)

## Syntactic agreement in neural networks

**Academic research project · Computational linguistics**

I explored subject–verb number agreement in language models, comparing how LSTM and BERT models handle syntactic dependencies with human psycholinguistic behavior. The project investigates linguistic structure and model behavior rather than treating aggregate language-model performance as the sole measure of understanding.

[Code and project notes](https://github.com/Akshat4112/syntactic-error-in-neural-networks)

## Interpretable disease entity recognition

**Academic research project · Biomedical NLP**

This collaborative project explored named-entity recognition for disease mentions and interpretation of model predictions. It combines sequence labeling on the NCBI Disease corpus with explanation approaches including LIME and GALE. The public implementation documents evaluation and transformer baselines; no newly reproduced benchmark result is claimed here.

[Code and project notes](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition)
