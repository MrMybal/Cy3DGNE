# Cy3DGNE 0.1.0

Statut : distribution des sources. Ce dépôt ne fournit pas de version binaire
empaquetée pour cette version. CyDoc 0.2.0 désigne l'outil documentaire ;
CyNNL 0.4+ est une dépendance distincte.

## Disponible dans les sources

- Amélioration CPU en C++20 et sérialisation des modèles.
- Amélioration Vulkan 1.3/Slang optionnelle dans un contexte possédé par l'hôte.
- Résidus bornés à 13 canaux depuis une pyramide G-buffer à quatre niveaux et
  48 caractéristiques.
- Réglages indépendants de structure/tonalité, historique et mélange de modèles.
- CLI de distillation CPU/GPU, scène de démonstration et exports du benchmark.
- Manuel hors ligne anglais/français généré avec CyDoc 0.2.0.

## Limites connues

- La CLI entraîne la scène incluse. Les jeux de données personnalisés demandent
  des images appariées via l'API C++.
- Les mesures du bilan portent sur la première vue d'entraînement et le SSIM
  est non standard. Elles n'établissent pas la qualité sur une vue inédite.
- Les voies GPU dépendent des fonctions activées et de la compatibilité du modèle.
- Les paquets CyNNL installés sans `cynnl::vk_headless` omettent les tests Vulkan
  et les benchmarks. L'intégration des sources fournit cette cible.
- Aucune compatibilité binaire ni certification de plateforme n'est déclarée ici.

Ces notes ne contiennent pas de liste distincte de défauts confirmés. Signalez
les problèmes reproductibles dans [GitHub Issues](https://github.com/MrMybal/Cy3DGNE/issues).
