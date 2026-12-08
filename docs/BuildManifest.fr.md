# Manifeste de construction de Cy3DGNE

Ce qu'un moteur qui compile lui-même les sources de Cy3DGNE doit savoir. C'est le cas de Cyngine,
qui ne lit pas le CMake de Cy3DGNE. Ce manifeste est tenu à jour à chaque changement de la
construction ; celui-ci décrit **Cy3DGNE 0.1.0 sur CyNNL 0.4.0**. Version anglaise :
`BuildManifest.md`.

## Bibliothèques et sources

| Bibliothèque | Sources | Dépend de |
|---|---|---|
| `cy3dgne_core` | `src/core/residual.cpp`, `pyramid.cpp`, `loss.cpp`, `temporal.cpp`, `model.cpp`, `session_cpu.cpp`, `scene.cpp` | `cynnl_core` (CyNNL 0.4.0) ; bibliothèque standard C++20 |
| `cy3dgne_vk` | `src/vk/session_vk.cpp`, `src/vk/shader_programs.cpp` | `cy3dgne_core`, `cynnl_vk` ; les SPIR-V de la section 3 |
| `cy3dgne_train` (outils seulement) | `src/train/distiller_cpu.cpp`, `src/train/distiller_gpu.cpp` (ce dernier avec Vulkan seulement) | `cy3dgne_core`, `cy3dgne_vk` ; `distiller_gpu.cpp` (distillation hors ligne) crée son propre `VkInstance` et son propre `VkDevice` : à garder hors de la bibliothèque que le moteur livre |
| `cy3dgne-train` (outil) | `src/train/cli_main.cpp` | `cy3dgne_train` |

Dossier d'inclusion : `include/`. `src/vk/shader_programs.cpp` inclut aussi `src/vk/programs.inc`
(même dossier). Quand le SPIR-V est embarqué, il inclut en plus `cy3dgne_builtin_spirv.hpp`, qui est
généré (section 2). Aucun autre fichier n'est généré.

Pour le moteur, la partie exécution est `cy3dgne_core` + `cy3dgne_vk`. `scene.cpp` (la scène
procédurale de démonstration et les mesures de qualité) ne sert qu'aux outils, aux tests et aux
mesures de performance. Il n'a ni état ni Vulkan : il peut rester dans `cy3dgne_core` ou passer du
côté des outils.

Tests :
- `tests/cpu/*.cpp` : `cy3dgne-tests-cpu`, 12 cas, sans GPU ;
- `tests/vulkan/*.cpp` : `cy3dgne-tests-vulkan`, 7 cas ; il faut un périphérique Vulkan et la cible
  `cynnl_vk_headless` de CyNNL.

Mesures de performance : `bench/` (facultatif).

## 1. Fichiers compilés avec des options propres

Aucun : pas de noyau SIMD, pas de source C, rien d'exclu selon la plateforme.

## 2. Définitions

| Définition | Où | Valeur |
|---|---|---|
| `CY3DGNE_EMBEDDED_SPIRV` | `src/vk/shader_programs.cpp` seulement | `0` (valeur par défaut si elle n'est pas définie) : l'hôte fournit le SPIR-V (`cy3dgne::vk::SpirvLibrary`, `VkEnhancerCreateInfo::shaderSource` ou `ExternalVkContext::shaderSource`). `1` : le CMake de Cy3DGNE embarque tous les programmes, via les en-têtes générés `<nom>_spv.hpp` et `cy3dgne_builtin_spirv.hpp`, dont le moteur n'a pas besoin |
| `CY3DGNE_HAS_VULKAN` | publique pour `cy3dgne_train` | `1` quand `distiller_gpu.cpp` est compilé, `0` sinon |
| `NOMINMAX`, `_CRT_SECURE_NO_WARNINGS` | Windows, sources propres de Cy3DGNE | toujours (privées) |
| `CYNGINE_BUILD_<PALIER>`, `CYNGINE_ASSERTS`, `NDEBUG` | posées par le moteur | Cy3DGNE n'en lit aucune ; `assert` suit `NDEBUG` |

Cy3DGNE n'a pas de macro de trace (`CYINSIGHTLIB_ENABLED` ne change rien) ni de `#pragma warning`.
Le reste vient de CyNNL (`VK_NO_PROTOTYPES`, volk) : voir le manifeste de CyNNL.

## 3. Programmes de shader

Les programmes sont compilés à la construction par `slangc` 2026.23.1 ; rien n'est compilé à
l'exécution. La liste se trouve dans `src/vk/programs.inc`. À l'exécution,
`cy3dgne::vk::spirvPrograms()` la donne, avec le type d'enregistrement de CyNNL,
`cynnl::vk::SpirvProgramInfo`. Commande pour chaque programme :

```
slangc shaders/kernels/<source> -target spirv -stage compute -entry <point d'entrée>
       -profile spirv_1_6 [-capability <c>]... [-D<définition>]...
       -fvk-use-entrypoint-name -emit-spirv-directly -O2
       -I shaders/public -I shaders/kernels -I <CyNNL>/shaders/public -o <nom>.spv
```

Tous les noms commencent par `cy3dgne_` : une même `IShaderBinarySource` de l'hôte peut donc servir
les programmes de CyNNL et ceux de Cy3DGNE.

La session cherche chaque programme dans cet ordre :
1. `VkEnhancerCreateInfo::shaderSource` ;
2. la source du contexte, `ExternalVkContext::shaderSource` ;
3. la copie embarquée.

Si un programme obligatoire manque, `VkEnhancerSession::create` échoue et nomme le programme. Si un
programme facultatif manque (DP4a, CoopMat, CoopVec), le chemin correspondant est seulement
désactivé.

Chargement :
- depuis un dossier : `cy3dgne::vk::SpirvLibrary::loadDirectory(dossier, /*requireAll=*/true)` ;
- depuis la mémoire : `add` ou `addBytes`.

Les outils hors ligne prennent aussi un dossier : `DistillConfig::spirvDirectory`, ou
`cy3dgne-train --spirv-dir <dossier>`.

Chaque SPIR-V est vérifié (`cynnl::vk::validateSpirv`) avant de devenir une pipeline. Les pipelines
utilisent le cache du contexte (`ExternalVkContext::pipelineCache`).

| SPIR-V | Source (`shaders/kernels/`) | Point d'entrée | Options | Nécessaire |
|---|---|---|---|---|
| `cy3dgne_pyramid_level0.spv` | `pyramid_build.slang` | `mainPyramidLevel0` | — | toujours |
| `cy3dgne_pyramid_level1.spv` | `pyramid_build.slang` | `mainPyramidLevel1` | — | toujours |
| `cy3dgne_pyramid_downsample.spv` | `pyramid_build.slang` | `mainPyramidDownsample` | `-DCY3DGNE_PYR_DOWNSAMPLE=1` | toujours |
| `cy3dgne_predict_fp16.spv` | `predict_residuals.slang` | `mainPredictResidualsFp16` | `-DCY3DGNE_MODE_FP16=1` | toujours (chemin sans vecteurs coopératifs) |
| `cy3dgne_predict_dp4a.spv` | `predict_residuals.slang` | `mainPredictResidualsDp4a` | `-capability sm_6_4` `-DCY3DGNE_MODE_DP4A=1` | chemin DP4a |
| `cy3dgne_predict_dp4a48_w16.spv` | `predict_residuals.slang` | `mainPredictResidualsDp4a48` | `-capability sm_6_4` `-DCY3DGNE_MODE_DP4A=1` `-DCY3DGNE_DP4A_W=16` | DP4a, largeur cachée 16 |
| `cy3dgne_predict_dp4a48_w32.spv` | `predict_residuals.slang` | `mainPredictResidualsDp4a48` | `-capability sm_6_4` `-DCY3DGNE_MODE_DP4A=1` `-DCY3DGNE_DP4A_W=32` | DP4a, largeur cachée 32 |
| `cy3dgne_predict_dp4a48_w64.spv` | `predict_residuals.slang` | `mainPredictResidualsDp4a48` | `-capability sm_6_4` `-DCY3DGNE_MODE_DP4A=1` `-DCY3DGNE_DP4A_W=64` | DP4a, largeur cachée 64 |
| `cy3dgne_predict_coopmat.spv` | `predict_residuals.slang` | `mainPredictResidualsCoopMat` | `-capability spvCooperativeMatrixKHR` `-DCY3DGNE_ENABLE_COOPMAT=1` | chemin CoopMat (sous-groupes de 32) |
| `cy3dgne_predict_coopvec.spv` | `predict_residuals.slang` | `mainPredictResidualsCoopVec` | `-capability spvCooperativeVectorNV` `-DCY3DGNE_ENABLE_COOPVEC=1` | chemin CoopVec |
| `cy3dgne_predict_analytical.spv` | `predict_residuals.slang` | `mainPredictResidualsAnalytical` | `-DCY3DGNE_MODE_ANALYTICAL=1` | toujours |
| `cy3dgne_extract_features.spv` | `predict_residuals.slang` | `mainExtractFeaturesOnly` | `-DCY3DGNE_MODE_EXTRACT=1` | toujours |
| `cy3dgne_blend_residuals.spv` | `predict_residuals.slang` | `mainBlendResiduals` | `-DCY3DGNE_MODE_BLEND=1` | toujours |
| `cy3dgne_temporal_stabilize.spv` | `temporal_stabilize.slang` | `mainTemporalStabilize` | — | toujours |
| `cy3dgne_composite_enhanced.spv` | `composite_enhanced.slang` | `mainCompositeEnhanced` | — | toujours |
| `cy3dgne_train_pseudo_targets.spv` | `train_pseudo_targets.slang` | `mainComputePseudoTargets` | — | toujours |

Les noyaux importent les modules publics de CyNNL (`import cynnl;` et les évaluateurs en ligne),
d'où l'option `-I <CyNNL>/shaders/public`. Il faut donc recompiler le SPIR-V quand ces modules
changent.

### Deux chemins

Le chemin est choisi d'après ce que le périphérique a **activé** (les capacités du `VkContext`),
jamais d'après le fabricant. Ordre en `Auto` : CoopVec > CoopMat > DP4a > FP16.

L'hôte peut forcer le chemin sans vecteurs coopératifs de deux façons :
- ne pas activer l'extension ;
- choisir le chemin avec `EnhanceParams::backend` ou `VkEnhancerCreateInfo::defaultBackend`
  (`GpuCoopMat`, `GpuDp4a`, `GpuFp16`).

`VkEnhancerSession::resolveBackend(demandé, emplacement)` indique le chemin réellement utilisé. Un
modèle `.cy3dgne` se charge sur tous les chemins : c'est le même fichier. Les tolérances par rapport
à la référence processeur sont dans `tests/vulkan/test_vk_parity.cpp`.

### Module public (importé par les shaders de l'hôte)

`shaders/public/cy3dgne.slang` (`import cy3dgne;`) contient :
- les constantes et les paquets de résidus ;
- l'extraction des caractéristiques ;
- les formules de composition.

Ajouter `shaders/public` et `<CyNNL>/shaders/public` aux `-I` de l'hôte. Le module ne déclare aucune
liaison globale : toute valeur est un paramètre. Il compile quand il est importé avec les options de
Cyveyl (`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`). Ses fonctions
prennent la profondeur en mètres : un shader de l'hôte convertit d'abord la sienne (Cyngine :
`* 0.01`).

## 4. Bibliothèques système

Cy3DGNE n'en ajoute aucune ; il hérite de celles de CyNNL (Linux : `pthread`, `dl`).

## 5. Dépendances

CyNNL **0.4.0** (`cynnl_core`, `cynnl_vk`). La version est vérifiée à la compilation par
`static_assert(CYNNL_VERSION >= 400)` dans `cy3dgne/core/types.hpp`. Aucune autre bibliothèque Cy*.

Le code tiers est dans `third_party/` avec sa licence (voir `third_party/README.md`) : doctest
2.4.11, pour les tests seulement. La configuration ne télécharge rien :
`FETCHCONTENT_FULLY_DISCONNECTED=ON` fonctionne.

## 6. Construction groupée (unity build)

Elle est prise en charge : `cy3dgne_core` et `cy3dgne_vk` se construisent avec
`CMAKE_UNITY_BUILD=ON` (vérifié avec Clang 23.1.7 sous Windows, palier Development). Aucune source
n'a besoin de rester seule.

## Conditions du moteur (ce que le code respecte)

- **Fils** : aucun. Cy3DGNE ne crée aucun fil ; son chemin processeur tourne sur le fil de
  l'appelant. L'évaluation processeur de CyNNL peut utiliser l'exécuteur ou le pool de CyNNL (voir
  son manifeste).
- **Ni soumission ni attente** dans le chemin de chaque image : chaque appel `record…` enregistre
  dans la liste de commandes de l'hôte. Le chargement d'un modèle se fait en deux temps :
  1. `prepareModel` crée les objets GPU et renvoie la taille de la zone de transit ;
  2. `recordLoadModel(cmd, emplacement, modèle, zone)` enregistre les copies, puis la barrière vers
     les noyaux de calcul.

  `loadModel(queue, cmdPool, …)` est la forme synchrone, pour les outils et les tests.
- **Unités** : la profondeur est donnée dans l'unité de l'hôte. `VkGbufferViews::depthToMeters` (et
  `GbufferView::depthToMeters`) la convertit en mètres (Cyngine : `0.01`). Les autres conventions
  sont écrites dans `cy3dgne/vk/session_vk.hpp` : normales dans l'espace de vue,
  `mv = prevUV - currUV` en unités d'UV, classes de matériau.
- **Mémoire** : rien n'est gardé après la destruction de la session (pas de singleton, pas de
  conteneur statique). Mémoire GPU par session : `VkEnhancerSession::allocatedDeviceMemoryBytes()`,
  plus le `VkNetwork` de chaque modèle (voir CyNNL). Un modèle remplacé pendant que des images sont
  en vol est rendu `maxFramesInFlight` images plus tard.
- **Déterminisme** : la session ne fait que de l'inférence (`VkNetwork` créé avec
  `enableTraining = false`, poids figés). La sortie d'une image dépend de ses entrées et de
  l'historique temporel, que `resetHistory()` efface.
- **Vulkan** : les en-têtes et le volk du moteur remplacent ceux de CyNNL (voir son manifeste).
  Vulkan 1.3.

## Vérifier une construction avec les outils du moteur

`python scripts/validate_cyngine.py` construit et teste les quatre paliers (Debug, Development,
Test, Shipping) avec les outils du moteur : Clang 23.1.7, CMake, Ninja, slangc et le fichier de
chaîne.

`CY3DGNE_CYNGINE_TIER` active `CY3DGNE_CYNGINE_STRICT` pour Cy3DGNE et `CYNNL_CYNGINE_STRICT` pour
la copie de CyNNL qu'il construit. Les options du moteur sont alors appliquées :
- Windows : `/W4 /WX`, `/utf-8 /EHsc /Zi`, `-ffp-contract=off -fno-fast-math`, `/MD`,
  `_ITERATOR_DEBUG_LEVEL=0`, code indépendant de la position ;
- Linux : `-Wall -Wextra -Wpedantic -Werror`, `-fuse-ld=lld`, libstdc++ liée statiquement.

Options du script :
- `--wsl` refait la même chose sous Linux depuis Windows ;
- `--no-embed-spirv` construit avec `CY3DGNE_EMBED_SPIRV=OFF` ; les tests chargent alors les
  fichiers SPIR-V produits par la construction.
