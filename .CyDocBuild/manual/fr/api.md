---
id: api
title: Repères de l'API publique
description: Trouver les en-têtes publics, paramètres, retours et le format des modèles.
section: Référence
parent: integration
order: 5
sourceRevision: 2
---

## Amélioration CPU {#cpu}

Incluez `cy3dgne/core/session_cpu.hpp`. L'espace de noms est `cy3dgne`.

```cpp
Status CpuEnhancerSession::setModel(uint32_t slot, Cy3dgneModel model);
Status CpuEnhancerSession::enhance(
    const GbufferView& gbuf, std::span<Float4> outputHDR,
    const EnhanceParams& params,
    cynnl::CpuPrecisionMode cpuPrecision = cynnl::CpuPrecisionMode::Fp32);
void CpuEnhancerSession::resetHistory() noexcept;
```

`slot` va de 0 à 7. `setModel` transfère un modèle dans la session. `enhance`
valide les vues d'entrée/sortie et calcule une image ; vérifiez `Status::ok()`
et traitez `message` en cas d'échec. `takeModel` retire un modèle et retourne une
valeur optionnelle ; `hasModel` et `model` inspectent un emplacement. Les
accesseurs d'inspection exposent la dernière pyramide et les résidus bruts ou
stabilisés.

## Enregistrement Vulkan {#vulkan}

Incluez `cy3dgne/vk/session_vk.hpp` ; utilisez l'espace `cy3dgne::vk`.

```cpp
static Result<VkEnhancerSession> VkEnhancerSession::create(
    const cynnl::vk::VkContext& ctx, const VkEnhancerCreateInfo& info);
Result<uint64_t> VkEnhancerSession::prepareModel(uint32_t slot, const Cy3dgneModel& model);
Status VkEnhancerSession::recordLoadModel(
    VkCommandBuffer cmd, uint32_t slot, const Cy3dgneModel& model,
    const cynnl::vk::StagingRange& staging);
Status VkEnhancerSession::recordEnhance(
    VkCommandBuffer cmd, const VkGbufferViews& gbuf, BufferSlice outputHDR,
    const EnhanceParams& params, const VkEnhanceTimestamps* timestamps = nullptr);
```

`ctx` désigne le contexte Vulkan de l'hôte. `cmd` appartient à l'hôte ; `gbuf`
et `outputHDR` contiennent les tranches des buffers de stockage. Les mesures
temporelles optionnelles utilisent un profileur CyNNL et un indice de requête
de base. L'enregistrement retourne un `Status` sans soumettre le travail.

Les méthodes distinctes sont `recordBuildGbufferPyramid`,
`recordPredictResiduals`, `recordTemporalStabilizeResiduals` et
`recordCompositeEnhanced`, dans cet ordre. Les aides à la distillation GPU
comprennent `recordExtractFeatures` et `recordComputePseudoTargets` ; construisez
d'abord la pyramide correspondante. Respectez le
[contrat de durée de vie et de barrières](doc:integration#vulkan-session).

## Distillation {#training}

Incluez `cy3dgne/train/distiller.hpp` et liez `cy3dgne::train`.

```cpp
Result<DistillReport> distillModel(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames = nullptr);
```

`cfg` choisit moteur, profil, style, résolution, échantillons de référence, vues,
étapes d'optimisation, taux d'apprentissage, graine, bornes et perte. Un pointeur
d'images nul calcule la démonstration. Sinon, chaque `SceneFrame` fournit le
G-buffer d'entrée et une image HDR de référence correspondante. Utilisez
`validateDistillConfig` et `validateTrainingFrames` pour diagnostiquer les
entrées invalides. `distillOnCpu` et `distillOnGpu` demandent une voie explicite.
Un `DistillReport` réussi contient le modèle, les mesures de qualité, les pertes,
le temps écoulé et le nom du moteur actif.

## Fichiers de modèles {#models}

Incluez `cy3dgne/core/model.hpp`. `Cy3dgneModel::load(path)` retourne un
`Result<Cy3dgneModel>` ; `model.save(path)` retourne un `Status`. Les variantes
en mémoire sont `serializeModel` et `deserializeModel`. Vérifiez chaque résultat.

Le format `.cy3dgne` est en version 1, distincte de celle de la bibliothèque.
Il comprend un en-tête de 64 octets (`CY3DGNE\0`), des contrôles CRC32 et des
sections alignées sur 64 octets : `META` pour l'identité et les dimensions,
`BNDS` pour les bornes, `METR` pour les mesures et `CNNL` pour le réseau incorporé.
Utilisez le chargeur public : une copie brute des structures ne constitue pas
nécessairement un fichier valide.
