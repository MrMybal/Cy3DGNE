---
id: training
title: Entraîner et évaluer les modèles
description: Utiliser la CLI ou les distillateurs C++ et interpréter les mesures.
section: Manuel
parent: overview
order: 4
sourceRevision: 1
---

## Entraîner la scène incluse {#cli}

```sh
./build/vk-release/cy3dgne-train --backend auto --preset balanced --look photoreal --width 128 --height 96 --spp 128 --views 3 --steps 250 --out photoreal.cy3dgne
```

Utilisez l'exécutable CPU avec `--backend cpu` pour travailler sans affichage.
Dans une compilation Vulkan, `auto` tente la distillation GPU et peut revenir au
CPU ; `gpu` demande explicitement la voie GPU. La CLI entraîne la scène de
démonstration intégrée et ne propose pas d'import de jeu de données. Pour vos
propres données, fournissez des images appariées via
l'[API de distillation C++](doc:api#training).

| Option | Défaut | Signification |
| --- | --- | --- |
| `--backend` | `auto` | `auto`, `gpu` ou `cpu` |
| `--preset` | `balanced` | `tiny` (2×16), `balanced` (2×32), `ultra` (3×64) |
| `--look` | `photoreal` | `photoreal`, `cinematic` ou `noir` |
| `--width`, `--height` | 128, 96 | Résolution d'entraînement ; chaque dimension de 1 à 16384 |
| `--spp` | 128 | Échantillons de référence par pixel ; 1–65536 |
| `--views` | 3 | Vues caméra ; 1–64 |
| `--steps` | 250 | Étapes d'optimisation ; 1–10000000 |
| `--lr` | 0.004 | Taux d'apprentissage fini dans (0,1] |
| `--device` | -1 | Indice GPU ; -1 sélectionne automatiquement |
| `--out` | `model.cy3dgne` | Destination du modèle |
| `--quiet` | désactivé | Masquer les journaux de chaque étape |
| `--help` | | Afficher les options actuelles |

## Signal d'apprentissage {#loss}

Les distillateurs ajustent les résidus bornés avec une perte dans le domaine
image comprenant log-luminance, gradients, albédo, SSS/contact et régularisation
des résidus. Les voies CPU et GPU utilisent les gradients de sortie ;
`TrainSignal::L2PseudoTargets` reste disponible pour comparaison. Le modèle
enregistre ses bornes, son style, les mesures d'entraînement et les données
CyNNL incorporées.

## Juger la qualité {#metrics}

Le bilan compare les résultats raster, analytique et neuronal à la référence.
Les mesures portent sur la première vue d'entraînement. Elles décrivent
l'ajustement à cette vue et non la généralisation. Évaluez des vues distinctes
et des contenus représentatifs avant d'utiliser un modèle dans un moteur.

Le PSNR utilise le RVB après compression tonale de Reinhard (`x / (1 + x)`), sur
les pixels de référence valides. Le SSIM est une mesure simplifiée non standard
sur des blocs de luminance 4×4 sans recouvrement ni fenêtre gaussienne ; il ne
se compare pas aux valeurs SSIM standard publiées. Les colonnes SSS/contact
restreignent l'évaluation aux masques correspondants. La netteté du damier
compare l'énergie haute fréquence de la sortie à celle de l'image de base dans
le masque du damier.

## Exporter des comparaisons {#benchmark}

```sh
./build/vk-release/bench/cy3dgne-bench --list-devices
./build/vk-release/bench/cy3dgne-bench --device 0 --iters 20 --dump-images dump_images
```

Le benchmark exporte des fichiers PPM après compression tonale ACES : raster,
référence, analytique, neuronal complet, structure seule, tonalité seule,
modèle B et visualisation des résidus. Mesurez sur votre GPU et votre pilote :
qualité d'entraînement, compilation initiale des pipelines et coût par image
sont des sujets distincts.
