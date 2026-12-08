---
id: troubleshooting
title: Résoudre les problèmes
description: Diagnostiquer configuration, modèles, buffers d'entrée et choix du GPU.
section: Manuel
parent: overview
order: 6
sourceRevision: 2
---

## CyNNL est introuvable {#dependency}

Vérifiez que `CYNNL_DIR` contient le CMakeLists.txt de CyNNL et une version 0.4
ou ultérieure. Le chemin par défaut est `../CyNNL`. Pour un paquet installé,
activez `CY3DGNE_USE_INSTALLED_CYNNL` et pointez `CMAKE_PREFIX_PATH` vers
l'installation. Une configuration réussie crée `cynnl::core` et les cibles
Cy3DGNE sélectionnées.

## CMake ne trouve pas Ninja ou le compilateur C++ {#toolchain}

Les préréglages fournis utilisent Ninja. Installez-le ainsi qu'une chaîne C++20.
Sous Windows, ouvrez d'abord le terminal développeur MSVC x64. `cpu-release`
constitue le parcours minimal si Vulkan et Slang ne sont pas nécessaires.

## Vulkan sélectionne un moteur inattendu {#gpu}

Inspectez `resolveBackend(requested, slot)` et les fonctions du périphérique.
CoopVec, CoopMat et DP4a sont optionnels et dépendent du matériel comme des
fonctions activées par l'hôte. Un modèle peut demander une voie de repli
différente d'un autre. Utilisez `--list-devices` dans le benchmark.

Pour les outils et tests autonomes utilisant HeadlessHost de CyNNL,
`CYNNL_VK_DEVICE` sélectionne un GPU par son nom et `CYNNL_VK_DISABLE` désactive
des voies comme `coopvec,coopmat,dp4a`. `CYNNL_VK_VALIDATION=1` active la couche
de validation Khronos installée. Ces variables configurent cet hôte, pas un
moteur externe possédant son propre contexte. La compilation initiale des
pipelines peut rendre le premier lancement beaucoup plus lent que les suivants.

## L'amélioration échoue ou semble incorrecte {#inputs}

Traitez chaque statut retourné avant de lire la sortie. Vérifiez le nombre de
pixels, l'alignement des tranches, les dimensions, les classes de matériau, le
HDR linéaire et les normales unitaires. Les vecteurs de mouvement doivent valoir
UV précédent moins UV courant. Désactivez la stabilisation pour isoler un
problème d'historique et réinitialisez celui-ci après une coupe. Pour Vulkan,
vérifiez les barrières mémoire de l'hôte et la durée de vie des ressources.

## Un modèle ne se charge pas {#model}

Utilisez un fichier `.cy3dgne` produit par l'écriture publique. Les fichiers
tronqués ou corrompus échouent à la validation. Un `.cynnl` n'est pas
interchangeable avec ce conteneur. Vérifiez `Result::ok()` et affichez le message
du statut. N'ignorez pas un échec en supposant qu'un moteur neuronal dispose
d'un modèle valide.

## La qualité change sur une nouvelle vue {#quality}

Le bilan de la CLI évalue une vue d'entraînement. Évaluez séparément les vues
inédites et les changements de scène, puis inspectez le bruit de la référence.
Enrichissez les données pertinentes avant d'augmenter la taille du réseau.
Consultez les [définitions des mesures](doc:training#metrics) avant de comparer
avec d'autres moteurs ou publications.
