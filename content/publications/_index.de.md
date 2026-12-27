---
title: "Forschung"
description: "Ausgewählte Forschungsarbeiten von Akshat Gupta zu Computer Vision, wissensgestützter Bildgenerierung, Sprecherrepräsentationen und interpretierbarer Sprachverarbeitung."
---

Meine Forschung beschäftigt sich damit, wie Machine-Learning-Systeme Informationen repräsentieren, Vorhersagen treffen und evaluiert werden können. Die Projekte umfassen publizierte Arbeiten, akademische Forschung und experimentelle Prototypen. Der jeweilige Entwicklungsstand ist angegeben.

## GlyphNet

**Publizierte Forschung · AAAI AICS 2023 · Computer Vision**

Als Mitautor habe ich untersucht, wie sich visuell ähnliche Webdomains als Bildklassifikationsproblem behandeln lassen. GlyphNet verwendet ein konvolutionelles neuronales Netz mit kanalbezogener und räumlicher Aufmerksamkeit zur Unterscheidung gerenderter Domainbilder. Der ursprüngliche Artikel berichtet einen AUC-Wert von 0,93 im eigenen Versuchsaufbau. Der separat gerenderte öffentliche Datensatz ist keine neue Reproduktion dieses Ergebnisses.

![Originale CNN-Architektur von GlyphNet mit Aufmerksamkeitsmodulen](/publications/architecture.png)

*Originale Architekturabbildung der GlyphNet-Forschungsarbeit.*

[Publikation und Ergebnisse (Englisch)](/publications/glyphnet/) · [Paper (Englisch)](https://arxiv.org/abs/2306.10392) · [Quellcode](https://github.com/Akshat4112/Glyphnet) · [Datensatz](https://huggingface.co/datasets/Akshat4112/Glyphnet)

## KGGLDM

**Masterarbeit · Wissensgraphen und generative KI**

In meiner Masterarbeit an der Universität Stuttgart habe ich untersucht, wie Wissensgraph-Embeddings latente Diffusionsmodelle konditionieren können. Ziel war es, Bildgenerierung durch konzeptionelle Beziehungen und Kombinationen vorgegebener Merkmale zu steuern. Die Arbeit betrachtete Bildqualität und Merkmalskonsistenz.

![Konzeptioneller KGGLDM-Ablauf vom Wissensgraphen über Embeddings und latente Diffusion zum generierten Bild](/projects/research/kggldm-concept.svg)

*Illustration der öffentlichen Beschreibung der Masterarbeit; keine experimentelle Ergebnisabbildung.*

[Offizielle Masterarbeitsbeschreibung (Englisch)](https://www.ki.uni-stuttgart.de/departments/ac/teaching/student-theses/KGGLDM--Knowledge-Graph-Guided-Diffusion-Models-for-advanced-learning/)

## SpeakerDiff

**Forschungsprototyp · Sprecherrepräsentationen**

Ich habe untersucht, wie ein Diffusionsmodell synthetische Sprecherrepräsentationen erzeugen kann. Die öffentliche Implementierung verwendet ein zeitstufenkonditioniertes mehrschichtiges Perzeptron zur Entrauschung 64-dimensionaler Embeddings. Es handelt sich um einen experimentellen Prototyp zur Erzeugung von Embeddings, nicht um ein umfassend validiertes System zur Stimmanonymisierung oder Stimmkonvertierung. Der Schutz der Sprecheridentität und die Verständlichkeit müssen gesondert evaluiert werden.

![Konzeptioneller SpeakerDiff-Ablauf vom Rauschen über ein zeitstufenkonditioniertes Modell zum synthetischen Sprecher-Embedding](/projects/research/speakerdiff-concept.svg)

*Schematische Darstellung auf Basis des öffentlichen Repositories; kein Benchmark- oder Audioergebnis.*

[Quellcode und Experimente](https://github.com/Akshat4112/speaker-diffusion) · [Artikel zur Stimmanonymisierung (Englisch)](/posts/speaker-anonymization/)

## Syntaktische Kongruenz in neuronalen Netzen

**Akademisches Forschungsprojekt · Computerlinguistik**

Ich habe die Übereinstimmung von Subjekt und Verb in Sprachmodellen untersucht. Dabei wurden LSTM- und BERT-Modelle im Umgang mit syntaktischen Abhängigkeiten mit menschlichem psycholinguistischem Verhalten verglichen. Das Projekt untersucht linguistische Strukturen und Modellverhalten über reine aggregierte Sprachmodellmetriken hinaus.

[Quellcode und Projektnotizen (Englisch)](https://github.com/Akshat4112/syntactic-error-in-neural-networks)

## Interpretierbare Erkennung von Krankheitsentitäten

**Akademisches Forschungsprojekt · Biomedizinische Sprachverarbeitung**

Dieses Gemeinschaftsprojekt untersuchte die Erkennung von Krankheitsentitäten und die Interpretation von Modellvorhersagen. Es verbindet Sequenzklassifikation auf Basis des NCBI Disease Corpus mit Erklärungsansätzen wie LIME und GALE. Die öffentliche Implementierung dokumentiert die Evaluation und Transformer-Baselines; hier werden keine neu reproduzierten Benchmarkergebnisse beansprucht.

[Quellcode und Projektnotizen (Englisch)](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition)
