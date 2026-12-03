---
id: controls
title: Réglages et résidus
description: Régler structure, tonalité, mélange des modèles et historique temporel.
section: Manuel
parent: integration
order: 3
sourceRevision: 1
---

## Réglages artistiques {#intensities}

`EnhanceParams::structureIntensity` et `toneIntensity` varient de 0 à 1.
La structure agit sur l'occlusion de contact et les résidus structurels locaux.
La tonalité règle le gain tonal, le rebond indirect pondéré par l'albédo et la
SSS activée selon le matériau.

```text
sortie = base * lerp(1, cAo, structure) * lerp(1, gTone, tonalite)
       + structure * dStruct + tonalite * (albedo * dBounce + dSss)
```

Les deux intensités à zéro restituent le pixel HDR d'origine bit pour bit.
Les valeurs intermédiaires permettent de comparer la structure seule,
la tonalité seule et l'amélioration complète.

## Bornes {#bounds}

Par défaut, `ResidualBounds` fixe le gain d'occlusion à 0,25–1,25, le gain tonal
à 0,8–1,2 et les limites absolues par canal à 0,5 pour la structure, 1,5 pour le
rebond et 1,5 pour la SSS. Le décodeur transforme une sortie neuronale nulle en
résidu neutre. Appelez `validateResidualBounds` pour des bornes personnalisées :
les valeurs doivent être finies, les intervalles de gain doivent contenir 1
strictement et les limites des deltas doivent être positives ou nulles.

Ces contraintes limitent les corrections sans établir l'exactitude physique
de l'éclairage prédit. Évaluez le résultat sur votre contenu.

## Mélanger les modèles {#blending}

Une session dispose de huit emplacements, numérotés de 0 à 7. Choisissez
`modelA`, `modelB` et `modelBlendAlpha` dans [0,1]. Zéro sélectionne A ; un
sélectionne B. Le mélange porte sur les paquets de résidus décodés. Utilisez
des bornes compatibles entre modèles pour une direction artistique prévisible.
`useEmaWeights` sélectionne les poids à moyenne mobile exponentielle.

## Réglages temporels {#temporal}

`TemporalConfig` contrôle le mélange de l'historique, le rejet par profondeur
relative, le rejet par normale et l'écrêtage selon la variance du voisinage.
`historyAlpha` vaut 0,85 par défaut. Les vecteurs de mouvement doivent utiliser
UV précédent moins UV courant. Rejetez l'historique invalide et réinitialisez-le
après une coupe, un changement de résolution ou un changement de scène sans
continuité. Utilisez `temporal.enabled = false` pour comparer sans stabilisation.

## Choisir le moteur {#backends}

Sur GPU, `Auto` privilégie les voies CoopVec, CoopMat, DP4a puis FP16 disponibles.
Le choix dépend aussi des fonctions du périphérique, des kernels activés et de
la compatibilité du modèle. `resolveBackend(requested, slot)` indique le moteur
choisi pour un modèle Vulkan chargé. Le moteur analytique ne demande pas de
modèle. Les sessions CPU proposent la référence et les précisions de CyNNL.

Les voies GPU ont des précisions différentes ; un traitement déterministe
n'implique pas une égalité bit à bit entre des GPU ou précisions différents.
