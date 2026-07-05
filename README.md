<div align="center">

# 🎯 Détection d'Objets — Architectures, Principes et Applications

**Focus sur la famille YOLO (You Only Look Once)**

*Projet de Recherche Individuel — Vision par Ordinateur / Deep Learning*

*Année universitaire 2025-2026*

---

</div>

## 📑 Table des matières

- [Introduction](#introduction)
- [1. Présentation de la détection d'objets](#1-présentation-de-la-détection-dobjets)
  - [1.1 Définition et objectifs](#11-définition-et-objectifs)
  - [1.2 Distinction avec d'autres tâches](#12-distinction-avec-dautres-tâches)
  - [1.3 Métriques d'évaluation](#13-métriques-dévaluation)
- [2. Taxonomie des architectures](#2-taxonomie-des-architectures-de-détection)
  - [2.1 Approches à deux étapes](#21-approches-à-deux-étapes-two-stage-detectors)
  - [2.2 Approches à une étape](#22-approches-à-une-étape-one-stage-detectors)
- [3. YOLO — You Only Look Once](#3-yolo--you-only-look-once)
  - [3.1 Principe fondamental](#31-principe-fondamental)
  - [3.2 YOLOv1](#32-yolov1-2016)
  - [3.3 YOLOv2 / YOLO9000](#33-yolov2--yolo9000-2017)
  - [3.4 YOLOv3](#34-yolov3-2018)
  - [3.5 YOLOv4](#35-yolov4-2020)
  - [3.6 YOLOv5](#36-yolov5-2020)
  - [3.7 YOLOv8 et au-delà](#37-yolov8-et-au-delà-2023)
- [4. Tableau comparatif](#4-tableau-comparatif-des-architectures)
- [5. Applications](#5-exemples-dapplications)
- [6. Exemple pratique](#6-exemple-pratique--détection-avec-yolov8)
- [Conclusion](#conclusion)
- [Références](#références)

---

## Introduction

La détection d'objets est l'une des tâches fondamentales de la vision par ordinateur. Contrairement à la classification d'images, qui attribue une seule étiquette à une image entière, la détection d'objets vise à **localiser et identifier simultanément** tous les objets d'intérêt présents dans une image, en les entourant de boîtes englobantes (*bounding boxes*). Cette double exigence — classification et localisation — en fait un problème nettement plus complexe.

Depuis l'avènement du deep learning, les performances en détection d'objets ont progressé de manière spectaculaire. Les approches traditionnelles, basées sur des descripteurs manuels (HOG, SIFT) et des classifieurs linéaires, ont cédé la place à des réseaux de neurones convolutifs profonds capables d'apprendre automatiquement des représentations hiérarchiques à partir des données.

Ce rapport présente les principales architectures dédiées à la détection d'objets, avec un focus particulier sur la famille **YOLO** (You Only Look Once), qui a révolutionné le domaine par sa rapidité et son efficacité.

---

## 1. Présentation de la détection d'objets

### 1.1 Définition et objectifs

La détection d'objets consiste à prédire, pour chaque objet présent dans une image, sa **classe** (voiture, piéton, animal…) ainsi que les **coordonnées de la boîte englobante** qui le délimite. Formellement, pour chaque objet détecté, le modèle produit un tuple :

```
(classe, x, y, largeur, hauteur, score_de_confiance)
```

### 1.2 Distinction avec d'autres tâches

| Tâche | Description |
|---|---|
| **Classification** | Attribue une seule étiquette à l'image entière, sans localisation |
| **Détection d'objets** | Localise et classifie chaque objet avec une bounding box |
| **Segmentation sémantique** | Classifie chaque pixel de l'image |
| **Segmentation d'instances** | Combine détection et segmentation pixel par pixel pour chaque objet |

### 1.3 Métriques d'évaluation

| Métrique | Description |
|---|---|
| **IoU** (Intersection over Union) | Mesure le recouvrement entre la boîte prédite et la boîte réelle. Un IoU > 0.5 est généralement considéré comme une détection correcte |
| **Precision / Recall** | La précision mesure la proportion de détections correctes ; le rappel mesure la proportion d'objets réels correctement détectés |
| **mAP** (mean Average Precision) | Moyenne des AP sur toutes les classes — métrique standard sur COCO et Pascal VOC |
| **FPS** (Frames Per Second) | Vitesse d'inférence, cruciale pour les applications temps réel |

---

## 2. Taxonomie des architectures de détection

### 2.1 Approches à deux étapes (Two-Stage Detectors)

Les détecteurs à deux étapes séparent le processus en deux phases : **génération de propositions de régions**, puis **classification et raffinement**.

#### R-CNN (2014)

L'architecture R-CNN (Regions with CNN features) a été la première à combiner la sélection sélective de régions avec des réseaux convolutifs. Elle extrait environ 2000 propositions de régions via Selective Search, puis passe chacune dans un CNN pour extraire des features, suivies d'un SVM pour la classification. Temps d'inférence : **~47 secondes par image**.

#### Fast R-CNN (2015)

Fast R-CNN améliore R-CNN en appliquant le CNN **une seule fois** sur l'image entière pour produire une carte de features. Les propositions de régions sont projetées sur cette carte via un **RoI Pooling Layer**, réduisant considérablement les calculs redondants. L'entraînement est de bout en bout avec une loss multi-tâche (classification + régression des bounding boxes).

#### Faster R-CNN (2016)

Faster R-CNN remplace Selective Search par un **Region Proposal Network (RPN)** intégré, qui partage les features convolutives avec le réseau de détection. Le RPN génère des ancres (*anchor boxes*) à plusieurs échelles et ratios. Cette architecture atteint **~5 FPS** avec VGG-16.

### 2.2 Approches à une étape (One-Stage Detectors)

Les détecteurs à une étape éliminent l'étape de proposition de régions et prédisent directement les classes et les bounding boxes en **un seul passage**.

#### SSD — Single Shot MultiBox Detector (2016)

SSD utilise une architecture **multi-échelle** : plusieurs couches de features maps de résolutions décroissantes détectent des objets de différentes tailles. Résultat : **59 FPS** pour 74.3% mAP sur VOC2007 (300×300).

#### RetinaNet (2017)

RetinaNet introduit la **Focal Loss**, qui résout le problème du déséquilibre entre les exemples positifs (objets) et négatifs (arrière-plan). En pondérant davantage les exemples difficiles, elle atteint une précision comparable aux détecteurs two-stage tout en conservant la vitesse des one-stage. RetinaNet utilise également un **Feature Pyramid Network (FPN)**.

---

## 3. YOLO — You Only Look Once

YOLO est l'architecture phare de la détection d'objets en temps réel. Son principe fondateur, énoncé par Joseph Redmon en 2016, consiste à reformuler la détection comme un **problème de régression unique** : une seule passe dans le réseau suffit pour prédire simultanément toutes les bounding boxes et leurs classes.

### 3.1 Principe fondamental

```
Image d'entrée ──► Grille S×S ──► Prédiction (B boîtes + C classes par cellule) ──► NMS ──► Détections finales
```

1. L'image d'entrée est divisée en une **grille S × S** (ex : 7×7 dans YOLOv1)
2. Chaque cellule prédit **B boîtes englobantes**, chacune avec un score de confiance
3. Chaque cellule prédit **C probabilités de classes** conditionnelles
4. Le **Non-Maximum Suppression (NMS)** filtre les détections redondantes

> **Sortie :** un tenseur de dimensions `S × S × (B × 5 + C)`, où 5 = (x, y, w, h, confiance)

### 3.2 YOLOv1 (2016)

- **Backbone :** inspiré de GoogLeNet — 24 couches conv + 2 FC
- **Grille :** 7×7, 2 boîtes/cellule, 20 classes (Pascal VOC)
- **Vitesse :** 45 FPS (Fast YOLO : 155 FPS)
- **Limites :** erreurs de localisation, difficulté avec les petits objets proches

### 3.3 YOLOv2 / YOLO9000 (2017)

- **Batch Normalization** sur toutes les couches convolutives
- **Anchor boxes** prédéfinies via k-means clustering
- Résolution d'entrée plus élevée : **416×416**
- Entraînement **multi-échelle** (robustesse à différentes résolutions)
- YOLO9000 : extension à **9000 classes** via un WordTree hiérarchique (COCO + ImageNet)

### 3.4 YOLOv3 (2018)

- **Backbone :** Darknet-53 (53 couches conv + connexions résiduelles)
- Prédiction à **3 échelles** via FPN simplifié (3 ancres × 3 échelles = 9 ancres)
- Classification **multi-label** (sigmoïde au lieu de softmax)
- **Performance :** 51.5% mAP sur COCO à 30+ FPS

### 3.5 YOLOv4 (2020)

Développé par Alexey Bochkovskiy, YOLOv4 systématise les innovations récentes :

| Catégorie | Techniques |
|---|---|
| **Bag of Freebies** (coût 0 à l'inférence) | Mosaic augmentation, CutMix, label smoothing, DropBlock |
| **Bag of Specials** (léger surcoût) | SPP, PAN, Mish activation, CSPNet |

- **Architecture :** CSPDarknet53 (backbone) + SPP + PAN (neck) + YOLOv3 head
- **Performance :** 43.5% AP sur COCO à **65 FPS** (Tesla V100)

### 3.6 YOLOv5 (2020)

Publié par **Ultralytics** en PyTorch (contrairement aux versions précédentes en Darknet/C), YOLOv5 se distingue par sa facilité d'utilisation et son écosystème complet. Variantes de taille :

| Modèle | Params | mAP (COCO) |
|---|---|---|
| YOLOv5**n** | 1.9M | 28.0% |
| YOLOv5**s** | 7.2M | 37.4% |
| YOLOv5**m** | 21.2M | 45.4% |
| YOLOv5**l** | 46.5M | 49.0% |
| YOLOv5**x** | 86.7M | 50.7% |

### 3.7 YOLOv8 et au-delà (2023+)

- **YOLOv8 :** tête de détection **anchor-free**, module C2f, framework unifié (détection + segmentation + classification + tracking)
- **YOLO-NAS :** recherche d'architecture neuronale automatisée
- **YOLOv9 :** PGI (Programmable Gradient Information) + GELAN
- **YOLOv10 :** NMS-free (suppression intégrée au réseau)

---

## 4. Tableau comparatif des architectures

| Architecture | Année | Type | Backbone | mAP (COCO) | FPS |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Faster R-CNN | 2016 | Two-stage | VGG-16 / ResNet | ~42% | ~5 |
| SSD 300 | 2016 | One-stage | VGG-16 | ~41% | ~59 |
| RetinaNet | 2017 | One-stage | ResNet + FPN | ~40% | ~12 |
| YOLOv3 | 2018 | One-stage | Darknet-53 | ~51% (AP50) | ~30 |
| YOLOv4 | 2020 | One-stage | CSPDarknet53 | ~43.5% | ~65 |
| YOLOv5x | 2020 | One-stage | CSPDarknet | ~50.7% | ~40 |
| YOLOv8x | 2023 | Anchor-free | CSP + C2f | ~53.9% | ~50 |

> *Les valeurs de mAP et FPS sont indicatives et dépendent des conditions d'évaluation (résolution, GPU, dataset).*

---

## 5. Exemples d'applications

### 🚗 Véhicules autonomes

Les véhicules doivent détecter en temps réel les piétons, cyclistes, autres véhicules, panneaux de signalisation et obstacles. YOLO est particulièrement adapté grâce à sa vitesse : les systèmes embarqués (NVIDIA Jetson) exécutent YOLOv5/v8 pour traiter les flux de plusieurs caméras simultanément. Tesla, Waymo et d'autres entreprises utilisent des architectures dérivées de ces principes.

### 📹 Surveillance vidéo

Les systèmes de vidéosurveillance intelligente utilisent la détection d'objets pour identifier automatiquement des comportements suspects, des intrusions dans des zones interdites, ou des objets abandonnés. YOLO permet de traiter des dizaines de flux vidéo en parallèle sur un seul serveur GPU.

### 🌾 Agriculture de précision

Les drones équipés de caméras utilisent la détection d'objets pour identifier les mauvaises herbes, les zones de stress hydrique, les maladies des cultures, et compter les fruits sur les arbres. YOLOv5 est fréquemment déployé sur des drones agricoles en raison de sa légèreté.

### 🏭 Industrie et contrôle qualité

Dans les chaînes de production, les systèmes de vision inspectent les produits pour détecter les défauts (rayures, fissures, composants manquants). Applications : inspection de circuits imprimés (PCB), tri de produits agricoles, contrôle d'emballages.

### 🏥 Imagerie médicale

La détection d'objets trouve des applications dans la localisation de tumeurs sur des radiographies, la détection de polypes dans des images de coloscopie, et l'identification de cellules anormales en histopathologie. Des adaptations de YOLO ont été proposées pour la détection de nodules pulmonaires sur des scanners CT.

---

## 6. Exemple pratique : détection avec YOLOv8

### Installation

```bash
pip install ultralytics
```

### Inférence rapide

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')              # charger le modèle pré-entraîné
results = model('image.jpg')             # inférence
results[0].show()                        # afficher les détections
results[0].save('output.jpg')            # sauvegarder le résultat
```

### Entraînement personnalisé (fine-tuning)

```python
model = YOLO('yolov8n.pt')
model.train(data='dataset.yaml', epochs=100, imgsz=640)
```

### Format d'annotation YOLO

Chaque image possède un fichier `.txt` associé, une ligne par objet :

```
classe  x_center  y_center  width  height
```

> Toutes les coordonnées sont normalisées entre 0 et 1.

---

## Conclusion

La détection d'objets a connu une transformation radicale grâce au deep learning. La famille YOLO illustre parfaitement cette évolution : en huit ans, elle est passée de YOLOv1, un concept novateur mais limité, à YOLOv8 et ses successeurs, des systèmes matures déployés dans des milliers d'applications industrielles.

**Tendances actuelles :**
- Architectures **anchor-free**
- Intégration de mécanismes d'**attention** (Transformers)
- Réduction de la taille des modèles pour le **edge computing** (TinyML)
- Unification des tâches (détection + segmentation + tracking)
- Modèles de fondation (**DINO**, **Grounding DINO**) pour la détection zero-shot

La démocratisation des outils (Ultralytics, Roboflow, CVAT) rend la détection d'objets accessible à des non-spécialistes, accélérant son adoption dans de nouveaux domaines.

---

## Références

1. Redmon, J. et al. (2016). *"You Only Look Once: Unified, Real-Time Object Detection."* CVPR 2016.
2. Redmon, J. & Farhadi, A. (2017). *"YOLO9000: Better, Faster, Stronger."* CVPR 2017.
3. Redmon, J. & Farhadi, A. (2018). *"YOLOv3: An Incremental Improvement."* arXiv:1804.02767.
4. Bochkovskiy, A. et al. (2020). *"YOLOv4: Optimal Speed and Accuracy of Object Detection."* arXiv:2004.10934.
5. Jocher, G. et al. (2020). *"YOLOv5."* Ultralytics. [github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)
6. Jocher, G. et al. (2023). *"YOLOv8."* Ultralytics. [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
7. Ren, S. et al. (2015). *"Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks."* NeurIPS 2015.
8. Liu, W. et al. (2016). *"SSD: Single Shot MultiBox Detector."* ECCV 2016.
9. Lin, T.-Y. et al. (2017). *"Focal Loss for Dense Object Detection (RetinaNet)."* ICCV 2017.
10. Lin, T.-Y. et al. (2014). *"Microsoft COCO: Common Objects in Context."* ECCV 2014.

---

<div align="center">

**Module :** Vision par Ordinateur / Deep Learning

</div>
