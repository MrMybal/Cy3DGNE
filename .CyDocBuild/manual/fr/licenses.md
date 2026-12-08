---
id: licenses
title: Licence et composants
description: Distinguer bibliothèque, composants GPU optionnels et outils documentaires.
section: Référence
parent: overview
order: 7
sourceRevision: 2
---

## Cy3DGNE {#project}

Cy3DGNE utilise la licence MIT. Conservez les mentions de copyright et
d'autorisation du fichier `LICENSE` du dépôt lors d'une redistribution.

## Composants {#components}

| Composant | Licence et périmètre |
| --- | --- |
| CyNNL 0.4+ | MIT ; exécution CPU et intégration Vulkan optionnelle |
| Vulkan-Headers | MIT OR Apache-2.0 ; en-têtes GPU fournis via CyNNL |
| volk | MIT ; chargeur Vulkan optionnel fourni via CyNNL |
| Slang | Apache-2.0 WITH LLVM-exception ; compilateur de shaders à la compilation ; sa distribution contient d'autres notices de composants |
| doctest 2.4.11 | MIT ; tests de développement uniquement |
| CyDoc 0.2.0 | MIT ; générateur documentaire et lecteur distribué |
| Marked | MIT ; compilation Markdown lors de la génération du manuel |
| Prism | MIT ; coloration syntaxique de la documentation |
| esbuild | MIT ; assemblage de la documentation à la génération |

Cet index ne remplace pas les notices complètes. Préservez les conditions des
distributions de CyNNL et de Slang retenues. Les notices du lecteur et des
outils documentaires sont dans `DocData/notices/`. Le manuel active le lecteur
d'images ; il n'active pas les modules optionnels Three.js, maillage, vidéo ou galerie.
