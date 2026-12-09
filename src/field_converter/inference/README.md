# Inférence qualitative sans vérité terrain

Ce package prépare un dataset externe, charge un modèle MLP/TCN/Transformer et
produit des prédictions denses de root sans utiliser de labels 3D.

## Repère et dimensions du terrain

Pour rester proche de la distribution d'entraînement, le terrain externe doit
idéalement suivre le repère FIFA utilisé par `data/pitch_points.txt` :

- dimensions proches de **105 m × 68 m** ;
- origine au centre du terrain ;
- longueur selon `x`, approximativement `[-52.5, 52.5]` m ;
- largeur selon `y`, approximativement `[-34, 34]` m ;
- plan du sol `z = 0`, avec `z` positif vers le haut dans le repère canonique.

Une différence de taille, d'origine ou d'échelle n'est pas corrigée par le
pipeline. Une homographie ou une calibration vers ce terrain canonique doit
être réalisée en amont si le dataset utilise un autre modèle de terrain.

## Position de caméra recommandée

Dans le training set actuel, les camera centers monde `C = -R.T @ t` sont dans
la fenêtre observée suivante :

| Axe | Minimum train | Maximum train | Moyenne ± écart-type |
|---|---:|---:|---:|
| `x` | -0.128 m | 0.323 m | 0.112 ± 0.120 m |
| `y` | -88.155 m | -66.729 m | -75.181 ± 6.200 m |
| `z` | 11.765 m | 19.039 m | 16.459 ± 2.102 m |

La caméra externe devrait idéalement se trouver dans, ou près de, cette
fenêtre. Une caméra réellement plus haute ou décalée reste hors distribution,
même après correction du côté du stade.

## Détection du côté opposé

`--world-alignment auto` est activé par défaut. Le pipeline compare la caméra
source à la distribution train avec quatre repères droits possibles :

- identité ;
- rotation de 180° autour de `x` : `(x,y,z) -> (x,-y,-z)` ;
- rotation de 180° autour de `y` : `(x,y,z) -> (-x,y,-z)` ;
- rotation de 180° autour de `z` : `(x,y,z) -> (-x,-y,z)`.

Une rotation automatique est appliquée seulement si :

1. la caméra source est à au moins 5 écarts-types du train sur un axe ;
2. la meilleure rotation réduit d'au moins 25 % le score RMS des z-scores.

Les fichiers de `data/data_inference` ne sont jamais modifiés. La rotation est
prise en compte pour les extrinsèques générées, le camera center, la direction
de caméra, les pitch points projetés, les rayons, les intersections sol, les
features caméra, les features normalisées et les sorties monde.

La translation extrinsèque `t`, les intrinsèques `K`, la distorsion `k`, les
pixels SAM2D, les boxes et les squelettes relatifs caméra restent inchangés.
Les prédictions exportent à la fois le repère aligné et le repère source.

Pour désactiver ou forcer la décision :

```bash
--world-alignment none
--world-alignment rotate_x_180
--world-alignment rotate_y_180
--world-alignment rotate_z_180
```

La correction ne traite volontairement que les inversions d'axes autour de
l'origine du terrain. Elle ne corrige ni une mauvaise unité, ni une translation
du terrain, ni une calibration `R/t` erronée.

## Entrées

```text
data/data_inference/
  boxes/<sequence>.npy
  cameras/<sequence>.npz       # K, R, t et éventuellement k
  skel_2d/<sequence>.npy
  skel_3d_relative/<sequence>.npy
  frames/<sequence>/*.jpg      # optionnel
```

Les tableaux personnes/temps peuvent être en `(T,N,...)` ou `(N,T,...)`. Le
fichier `pitch_points.txt` doit décrire le terrain canonique et les dimensions
d'image sont lues depuis `K`, ou fournies avec `--image-size WIDTH HEIGHT`.

## Artefacts

Le preprocessing écrit par défaut :

```text
data/data_inference/features/
data/data_inference/features_normalized/
data/data_inference/ground_intersection/
data/data_inference/root_init_cam/
data/data_inference/root_init_cam_normalized/
```

Les `.npz` conservent notamment `R_source`, `t_source`, la rotation choisie et
les camera centers avant/après alignement. Les prédictions finales vont dans :

```text
outputs/predictions/inference/<run_name>/<sequence>/
```

Le YAML exact du run est obligatoire : un checkpoint `.pt` ne contient pas à
lui seul l'architecture et la sélection des features.

## Inférence configurable et lissage du root

Les traitements s'appliquent au checkpoint existant, sans entraînement. Les
scripts et commandes Slurm sont détaillés dans
[scripts/inference/README.md](../../../scripts/inference/README.md).

Le CLI accepte un profil `--inference-config` YAML/JSON séparé du YAML
d'entraînement, avec les champs `source_fps`, `target_fps`, `inference_stride`,
`smoothing` et `output_dir` :

```bash
python -m field_converter.inference \
  --model-type transformer \
  --config outputs/eval_reports/root_transformer_v1_delta_new_root_init_wo_vj_gi_pp_k/config_used.yaml \
  --checkpoint best \
  --sequence ekstraklasa_001999 \
  --source-fps 25 --target-fps 50 \
  --inference-config configs/inference/ekstraklasa_smooth.yaml
```

Ce profil utilise stride 5 et Butterworth 2 Hz/ordre 3, avec des sorties dans
`outputs/predictions/inference_smoothed/<run_name>/<sequence>/`. Les options
`--source-fps`, `--target-fps`, `--inference-stride`, `--smoothing-config` et `--output-dir` remplacent les champs
correspondants du profil. L'absence de profil/overrides conserve le comportement
historique du CLI direct. Le stride ne concerne que TCN/Transformer et ne change
ni la fenêtre d'entraînement, ni le checkpoint. Pour un MLP, omettre le stride
du profil et du CLI ; une valeur explicite est rejetée.

Le lissage opère après dénormalisation et fusion des fenêtres, dans le repère
monde fixe du terrain. Les roots caméra, normalisés, monde source, les joints 3D
et les projections 2D sont reconstruits de façon cohérente. La pose relative
SAM3D reste identique ; seules les translations du squelette changent.

Butterworth utilise `cutoff_hz`, `order`, `min_segment_frames` et `max_gap_s`.
L'application aller-retour est hors ligne, non causale, sans décalage de phase.
Chaque trou de suivi ou reset coupe le segment ; les segments de moins de
32 frames (preset) ou trop courts pour le padding sont conservés. Les timestamps
doivent être réguliers dans chaque segment et la coupure inférieure à Nyquist.
Les presets gaussien (sigma 80 ms), Butterworth 3 Hz et identity sont disponibles
dans `configs/inference/`. Le filtre identity désactive le lissage.

Un filtre actif nécessite une chronologie connue. `--source-fps` en fournit une
lors du rééchantillonnage ; `--timestamps-path` accepte des timestamps réels
`.npy` ou `.npz` pour une seule séquence. Les frontières de plan/tracking peuvent
être fournies avec `--reset-mask-path` de forme `(T,)` ou `(N,T)`.

Le module `field_converter.inference.postprocess` applique les mêmes filtres à
un `predictions.npz` existant, sans GPU ni modèle. Il reçoit `--input`,
`--output-dir` (dossier exact de séquence) et `--smoothing-config`. Les anciens
exports nécessitent `--normalization-stats` du run pour produire les coordonnées
normalisées ; les nouveaux exports incluent ces statistiques. Le root brut,
lorsqu'il existe, sert de point de départ pour éviter le lissage cumulatif.

`root_world_raw_m`, `root_raw_m` et `root_raw_norm` conservent les prédictions
brutes ; `root_world_pred_m`, `root_pred_m`, `root_pred_norm`, les joints et les
projections correspondent aux prédictions finales. `root_delta_pred_*` conserve
la correction brute du modèle ; `root_delta_final_*` est le root final moins le
root initial. `root_normalization_mean_m` et `root_normalization_std_m` permettent
le retraitement sans recharger les statistiques depuis le disque.
`summary.json` exporte
le filtre effectif, le stride réel et `smoothing_diagnostics` avant/après :
seconde différence médiane/P95, RMS passe-haut 3 Hz, réductions et déplacement
appliqué. Ces mesures de régularité ne remplacent pas une erreur 3D contre GT.
