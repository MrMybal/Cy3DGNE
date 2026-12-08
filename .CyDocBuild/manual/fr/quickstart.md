---
id: quickstart
title: Compiler et démarrer
description: Compiler les outils CPU et produire un premier modèle.
section: Manuel
parent: overview
order: 1
sourceRevision: 2
---

## Prérequis {#requirements}

Utilisez un compilateur C++20, CMake 3.23+, Ninja et les sources de CyNNL en
version 0.4 ou ultérieure. Placez CyNNL à côté de Cy3DGNE ou précisez
`-DCYNNL_DIR` à la configuration. La compilation CPU ne demande ni Vulkan ni
Slang. Les tests utilisent la copie de doctest 2.4.11 placée dans
`third_party/` ; rien n'est téléchargé.

Sous Windows, utilisez un terminal développeur MSVC x64 avec CMake et Ninja dans
le PATH. Sous Linux, utilisez une chaîne GCC ou Clang prenant en charge C++20.

## Compilation CPU {#cpu}

Depuis la racine des sources de Cy3DGNE :

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release --output-on-failure
```

Si CyNNL est ailleurs, configurez avec
`cmake --preset cpu-release -DCYNNL_DIR=/path/to/CyNNL`.
La sortie contient le programme d'entraînement et l'exécutable des tests CPU.

## Premier modèle {#first-model}

```sh
./build/cpu-release/cy3dgne-train --backend cpu --preset tiny --look photoreal --width 48 --height 36 --spp 16 --views 3 --steps 40 --out model.cy3dgne
```

Sous Windows, utilisez `./build/cpu-release/cy3dgne-train.exe`. Le programme
calcule la scène de démonstration incluse, entraîne un petit modèle et écrit
`model.cy3dgne`. Il affiche le moteur utilisé, la perte et les mesures de
qualité. Ce calcul court illustre le parcours ; augmentez le nombre
d'échantillons et l'effort d'entraînement pour étudier la qualité.

## Compilation Vulkan optionnelle {#vulkan}

CyNNL fournit l'intégration du compilateur de shaders ainsi que les en-têtes et
le chargeur Vulkan. Sa compilation Vulkan demande aussi la chaîne Slang choisie
par CyNNL. L'exécution GPU exige un périphérique et un pilote compatibles
Vulkan 1.3.

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
```

Le benchmark se trouve dans `build/vk-release/bench/` et les tests GPU dans
`build/vk-release/tests/vulkan/`. Ces cibles demandent `cynnl::vk_headless`, fourni
avec les sources de CyNNL ; un paquet installé sans cette cible les omet.
Pour intégrer la bibliothèque, suivez le [guide du moteur de rendu](doc:integration).
