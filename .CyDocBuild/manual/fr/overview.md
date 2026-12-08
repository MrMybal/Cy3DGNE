---
id: overview
title: Cy3DGNE
description: Améliorer le rendu par des résidus bornés guidés par le G-buffer.
section: Manuel
order: 0
sourceRevision: 2
---

## Rôle de Cy3DGNE {#purpose}

Cy3DGNE (Cy 3D-Guided Neural Enhancement) est une bibliothèque C++20 destinée aux
développeurs de moteurs de rendu. Elle apprend une correction compacte d'une
image HDR existante à partir d'une référence calculée par path tracing.
Profondeur, normales, matériaux et vecteurs de mouvement guident cette
correction. Elle propose une référence CPU, un moteur Vulkan 1.3/Slang
optionnel et un programme de distillation en ligne de commande.

La bibliothèque modifie l'éclairage de l'image par des résidus bornés. Elle ne
génère pas de géométrie et ne remplace pas le moteur hôte. La qualité dépend des
données d'apprentissage, de la capacité du modèle et des buffers d'entrée. Un
modèle ajusté à la scène de démonstration incluse ne constitue pas un modèle
d'éclairage universel pour des jeux arbitraires.

## Choisir un parcours {#workflows}

```image
{"id":"demo-comparison","src":"assets/demo-comparison.png","alt":"Scène incluse : entrée raster à gauche, amélioration neuronale au centre et référence path tracing à droite.","controls":"minimal"}
```

De gauche à droite : entrée raster, sortie neuronale Balanced et référence path
tracing. Ces images proviennent du benchmark réel après compression tonale ACES.
Le modèle a été entraîné sur cette scène ; la comparaison illustre cet ajustement.

- [Compiler et entraîner un premier modèle](doc:quickstart).
- [Raccorder votre moteur de rendu](doc:integration).
- [Choisir les réglages et modèles](doc:controls).
- [Entraîner et évaluer](doc:training).
- [Trouver les points d'entrée publics](doc:api).
- [Résoudre les problèmes courants](doc:troubleshooting).

## Chaîne de traitement {#pipeline}

Les quatre passes construisent une pyramide de G-buffer à quatre niveaux,
prédisent un résidu à 13 canaux à partir de 48 caractéristiques, stabilisent
les résidus avec l'historique valide, puis composent la sortie sur l'image HDR
originale. Le filtrage temporel porte sur les résidus ; il n'applique pas de
flou spatial à l'image de base.

Les intensités de structure et de tonalité sont indépendantes. Les mettre toutes
deux à zéro restitue l'entrée bit pour bit. Un moteur analytique fonctionne sans
modèle neuronal. Les modèles utilisent les profils Tiny (2 × 16), Balanced
(2 × 32) ou Ultra (3 × 64).

## Distribution et licence {#distribution}

La version actuelle des sources est 0.1.0 et utilise CyNNL 0.4 ou ultérieur.
Ce dépôt fournit les sources ; compilez les outils pour votre plateforme.
Cy3DGNE est sous licence MIT. Consultez le fichier `LICENSE` du dépôt et les
[notices des composants](doc:licenses). Conservez le dossier Documentation
complet lorsque vous copiez le manuel.
