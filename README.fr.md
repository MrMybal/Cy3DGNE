<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel (HTML local)</a><br>
      <a href="https://github.com/MrMybal/Cy3DGNE">GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy 3D-Guided Neural Enhancement</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version des sources</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>DISTRIBUTION DES SOURCES</strong></p>
      <p><sub>CyNNL 0.4+ · CyDoc 0.2.0</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">Cy3DGNE</h1>

Une bibliothèque de rendu pour les développeurs souhaitant améliorer une image
HDR existante par des corrections neuronales compactes guidées par le G-buffer.
Cy3DGNE fournit une référence CPU C++20, un moteur Vulkan/Slang optionnel et une
distillation de modèles sur CPU ou GPU.

> **0.1.0 · Distribution des sources**
>
> Compilez avec CyNNL 0.4 ou ultérieur. Consultez les
> [notes de version et limites connues](VERSION.fr.md) avant l'intégration.

[![Scène incluse : entrée raster, sortie neuronale Balanced et référence path tracing, de gauche à droite](assets/screenshots/demo-comparison.png)](assets/screenshots/demo-comparison.png)

De gauche à droite : entrée raster, amélioration neuronale et référence path
tracing, exportées par le benchmark réel après compression tonale ACES. Le
modèle a été entraîné sur cette scène ; l'image illustre son ajustement à celle-ci.

## Fonctionnement

L'hôte fournit couleur HDR, albédo/rugosité, normales/métallicité, profondeur
linéaire, vecteurs de mouvement et classes de matériau. Cy3DGNE construit une
pyramide à quatre niveaux, extrait 48 caractéristiques par pixel, prédit
13 canaux de résidus bornés, stabilise ces résidus dans le temps puis les
compose sur l'image HDR d'origine.

Structure et tonalité se règlent indépendamment. Mettre les deux intensités à
zéro restitue l'image de base bit pour bit. Le filtrage temporel porte sur les
résidus. La bibliothèque ne génère pas de géométrie ; la qualité d'éclairage
dépend du modèle, des données d'apprentissage et des buffers fournis.

- **CPU et Vulkan optionnel** : la session GPU enregistre dans le tampon de
  commandes de l'hôte, qui conserve périphérique, file et synchronisation.
- **Petits modèles** : Tiny (2×16), Balanced (2×32), Ultra (3×64), huit
  emplacements et mélange en direct entre deux modèles sélectionnés.
- **Choix du moteur** : voies CoopVec, CoopMat, DP4a et FP16 selon les fonctions
  activées et la compatibilité du modèle ; le mode analytique ne demande pas de modèle.
- **Distillation** : scène de démonstration avec référence path tracing, trois
  styles de référence et API C++ acceptant des images appariées personnalisées.
- **Conteneur de modèle** : les fichiers `.cy3dgne` versionnés incluent bornes,
  mesures et réseau CyNNL avec contrôles CRC32.

Consultez le [manuel](Documentation/Documentation.html#/fr/overview) pour les
conventions des buffers, l'intégration, les réglages, l'entraînement et l'API.
Après clonage, ouvrez `Documentation/Documentation.html` localement avec le
dossier `DocData/` complet à ses côtés. La lecture ne demande ni serveur ni Node.js.

---

## Installation

Cette version fournit les sources. Utilisez un compilateur C++20, CMake 3.23+,
Ninja et [CyNNL 0.4+](https://github.com/MrMybal/CyNNL) (dépôt privé ; accès requis).
Sous Windows, utilisez
un terminal développeur MSVC x64 ; sous Linux, une chaîne GCC ou Clang adaptée.
L'exécution Vulkan demande aussi un périphérique/pilote Vulkan 1.3 compatible et
le compilateur Slang sélectionné par CyNNL. L'exécution et les outils de
distillation ne demandent ni CUDA, ni Python, ni PyTorch.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/Cy3DGNE.git
cd Cy3DGNE
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release --output-on-failure
```

Gardez les deux dépôts côte à côte ou passez `-DCYNNL_DIR=/path/to/CyNNL` à la
configuration. La révision de CyNNL doit contenir la version 0.4 ou ultérieure.

### Entraîner un premier modèle

```sh
./build/cpu-release/cy3dgne-train --backend cpu --preset tiny --look photoreal --width 48 --height 36 --spp 16 --views 3 --steps 40 --out model.cy3dgne
```

Sous Windows, ajoutez `.exe` aux noms d'exécutables. La CLI entraîne la scène
incluse ; les données personnalisées passent par `distillModel` avec des
`SceneFrame` précalculées en C++. Les mesures du bilan portent sur la première
vue d'entraînement. Le SSIM utilise des blocs de luminance 4×4 et n'est pas
standard. Évaluez les vues inédites séparément avant de conclure sur la généralisation.

<details>
<summary>Compilation Vulkan, benchmarks et intégration CMake</summary>

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
./build/vk-release/bench/cy3dgne-bench --list-devices
./build/vk-release/bench/cy3dgne-bench --device 0 --iters 20 --dump-images dump_images
```

CyNNL fournit les en-têtes Vulkan, volk et les outils de compilation de shaders.
Son résolveur Slang utilise `CYNNL_SLANGC_PATH`, un compilateur système ou un
téléchargement épinglé. Les tests GPU et benchmarks demandent la cible
`cynnl::vk_headless` fournie avec les sources.

Pour intégrer avec CMake, liez `cy3dgne::core`, `cy3dgne::vk` ou `cy3dgne::train`
selon vos besoins. Désactivez tests et benchmarks avant d'ajouter Cy3DGNE comme
sous-répertoire. `CY3DGNE_USE_INSTALLED_CYNNL=ON` sélectionne
`find_package(CyNNL 0.4)` au lieu des sources. Consultez le
[guide d'intégration](Documentation/Documentation.html#/fr/integration).

Le workflow CPU GitHub Actions utilise la variable de dépôt `CYNNL_REPOSITORY`
(`owner/CyNNL`), la variable optionnelle `CYNNL_REF` et, pour des sources privées,
`CYNNL_TOKEN`. La révision choisie doit contenir CyNNL 0.4+. Consultez
[.github/workflows/ci.yml](.github/workflows/ci.yml).

Un moteur qui compile lui-même les sources trouve la liste des sources, les
définitions et les programmes SPIR-V dans
[docs/BuildManifest.fr.md](docs/BuildManifest.fr.md).
`python scripts/validate_cyngine.py` construit et teste les quatre paliers de
Cyngine avec la chaîne Clang 23.1.7 du moteur (`--wsl` ajoute Linux).

</details>

---

## Licence

Cy3DGNE utilise la [licence MIT](LICENSE). Préservez les notices complètes des
composants redistribués. Le tableau indique leurs rôles et ne remplace pas leurs
conditions d'utilisation.

| Bibliothèque · source | Licence · conditions | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Exécution CPU et intégration Vulkan optionnelle |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [MIT OR Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | En-têtes GPU optionnels via CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Chargeur Vulkan optionnel via CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) et notices des composants distribués | Compilateur de shaders GPU à la compilation |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests de développement |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/notices/CyDoc-LICENSE.txt) | Génération documentaire et lecteur |
| [Marked](https://github.com/markedjs/marked) | [MIT](Documentation/DocData/notices/marked-LICENSE.txt) | Compilation Markdown à la génération du manuel |
| [Prism](https://github.com/PrismJS/prism) | [MIT](Documentation/DocData/notices/Prism-LICENSE.txt) | Coloration syntaxique documentaire |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/notices/esbuild-LICENSE.txt) | Assemblage documentaire à la génération |

## Références

- [English manual](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Version notes](VERSION.md) · [Notes de version](VERSION.fr.md)
- [Dépôt des sources](https://github.com/MrMybal/Cy3DGNE) · [Problèmes](https://github.com/MrMybal/Cy3DGNE/issues)
