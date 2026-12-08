---
id: integration
title: Intégrer un moteur de rendu
description: Fournir le G-buffer, exécuter une session et synchroniser Vulkan.
section: Manuel
parent: overview
order: 2
sourceRevision: 2
---

## Lier la bibliothèque {#link}

Ajoutez Cy3DGNE comme sous-répertoire CMake et liez `cy3dgne::core` pour le CPU,
`cy3dgne::vk` pour Vulkan ou `cy3dgne::train` pour la distillation. Définissez
les options avant `add_subdirectory` ; désactivez tests et benchmarks lors de
l'intégration. CyNNL est utilisé directement, sans copier ses sources dans Cy3DGNE.

```cmake
set(CY3DGNE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CY3DGNE_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(CY3DGNE_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
add_subdirectory(external/Cy3DGNE)
target_link_libraries(my_renderer PRIVATE cy3dgne::core)
```

Définissez `CYNNL_DIR` si les sources correspondantes ne sont pas à côté de
Cy3DGNE. L'option `CY3DGNE_USE_INSTALLED_CYNNL=ON` utilise à la place
`find_package(CyNNL 0.4 CONFIG REQUIRED)`.

## Fournir les buffers d'entrée {#buffers}

`GbufferView` ne possède pas ses données. Ses tableaux sont rangés par lignes,
contiennent chacun exactement `width * height` éléments et doivent rester
valides pendant l'appel CPU.

| Champ | Élément et signification |
| --- | --- |
| `baseColorHDR` | `Float4` : RVB HDR linéaire ; alpha indique la validité géométrique |
| `albedoRoughness` | `Float4` : albédo RVB linéaire et rugosité dans [0,1] |
| `normalMetallic` | `Float4` : normale XYZ unitaire en espace vue (seuls la valeur absolue de z, qui mesure l'orientation face à la caméra, et les écarts entre voisins comptent) et métallicité dans [0,1] |
| `depth` | `float` : profondeur linéaire en espace vue, dans l'unité de l'hôte ; `depthToMeters` la convertit |
| `motionVectors` | `Float2` : UV précédent moins UV courant, en unités UV normalisées |
| `materialClassId` | `uint32_t` : Dielectric=0, Metal=1, Skin=2, Foliage=3, Fabric=4 |

Les modèles sont entraînés avec une profondeur en mètres. Réglez
`depthToMeters` sur la taille d'une unité de profondeur de l'hôte, en mètres :
1 pour des mètres (valeur par défaut), 0,01 pour des centimètres. Le même champ
existe dans `VkGbufferViews`. Conservez des espaces et unités cohérents entre
les images. Skin et Foliage
activent le résidu SSS ; les autres classes reçoivent un résidu SSS nul.
La sortie HDR contient le même nombre de pixels `Float4`.

## Session CPU {#cpu-session}

Avec un `GbufferView gbuf` valide et une vue de sortie nommée `output` :

```cpp
#include "cy3dgne/core/session_cpu.hpp"

cy3dgne::CpuEnhancerSession session;
cy3dgne::EnhanceParams params;
params.backend = cy3dgne::EnhancerBackend::Analytical;
auto status = session.enhance(gbuf, output, params);
if (!status.ok()) {
    // Traiter status.message dans l'application hôte.
}
```

Chargez un fichier `.cy3dgne` avec `Cy3dgneModel::load`, vérifiez son `Result`,
puis déplacez le modèle dans `session.setModel(slot, model)`. Vérifiez le
`Status` retourné. Sélectionnez cet emplacement avec `params.modelA` et utilisez
`Auto` ou `CpuRef` pour l'évaluation neuronale. Consultez les
[réglages](doc:controls) avant d'activer le mélange.

## Propriété et durée de vie Vulkan {#vulkan-session}

`VkEnhancerSession` utilise un `VkContext` de CyNNL ; l'hôte possède l'instance,
le périphérique et la file Vulkan. `create(ctx, info)` retourne un
`Result<VkEnhancerSession>`. Définissez les dimensions maximales dans
`VkEnhancerCreateInfo`.

Chargez un modèle en deux temps, sans soumission ni attente au milieu d'une
image :

1. `prepareModel(slot, model)` crée les objets GPU du modèle et renvoie le
   nombre d'octets de transit nécessaires.
2. `recordLoadModel(cmd, slot, model, staging)` écrit les poids dans la zone de
   transit projetée en mémoire par l'hôte, enregistre les copies et une barrière
   vers les passes de calcul, puis installe le modèle pour toutes les commandes
   enregistrées ensuite.

Gardez la zone de transit valide jusqu'à la fin de `cmd`. Remplacer ainsi un
modèle déjà chargé demande le suivi des images (`maxFramesInFlight > 0`). Les
outils et les tests peuvent utiliser à la place la forme synchrone
`loadModel(slot, queue, cmdPool, model)`.

Les programmes de calcul sont compilés en SPIR-V à la construction de Cy3DGNE.
Pour les fournir vous-même, par exemple depuis des fichiers, chargez une
`cy3dgne::vk::SpirvLibrary` et renseignez `VkEnhancerCreateInfo::shaderSource`.

Fournissez les `VkGbufferViews` par des tranches de buffers de stockage ayant
les mêmes dispositions que la vue CPU. Les décalages doivent respecter
`minStorageBufferOffsetAlignment` et les buffers couvrir tous les pixels.
Gardez les ressources valides jusqu'à la fin du travail GPU.

`recordEnhance(cmd, gbuf, outputHDR, params)` enregistre toutes les passes dans
le tampon de commandes de l'hôte. Vérifiez chaque `Status` : un échec de
validation n'enregistre aucune commande pour cet appel. L'hôte doit rendre les
écritures du G-buffer visibles avant les lectures compute, puis ajouter une
barrière entre les écritures compute de sortie et leur prochain consommateur.
L'enregistrement ne soumet pas le travail et n'attend pas sa fin.

Avec `maxFramesInFlight > 0`, appelez `beginFrame(frameIndex)` une fois par image
après avoir attendu le travail de `frameIndex - maxFramesInFlight` ; les indices
doivent croître strictement. Cela permet de recycler les descripteurs et les
anciens modèles. Sans suivi des images, le remplacement d'un modèle attend
que la file soit inactive.

Appelez `resetHistory()` après une coupe ou un changement d'entrée incompatible.
Pour ordonnancer les passes séparément, consultez la [référence API](doc:api#vulkan).
