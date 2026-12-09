# Dictionnaire de données Ekstraklasa-3D

Le dictionnaire couvre les deux mi-temps. Les chemins ci-dessous sont relatifs à une partition telle que `shards/0013/`. Le manifeste de mi-temps localise les partitions par plages **`[first_frame, stop_frame)`**. Pour un modèle de lecture, voir le [guide du Sample](README.md).

## Clés et temps

| Unité | Clé et conventions |
| --- | --- |
| Image, calibration broadcast | `(match_id, half_id, file_name)`. `file_name` est l’indice entier source à base zéro, remis à zéro à chaque mi-temps. `match_id` et `half_id` sont hérités du manifeste pour les tables qui ne comportent que `file_name`. |
| Observation joueur-image | `(match_id, half_id, file_name, detection_id)`. `detection_id` identifie une détection dans son contexte source. La clé reste identique dans le Sample et les exports complets. |
| Tracklet | `(match_id, half_id, tracklet_id)`. Un entier négatif, lorsqu’il existe, repère une observation isolée sans association. Les résumés d’un tracklet peuvent apparaître dans plusieurs partitions. |
| Index technique | `obs_index` est la position à base zéro dans le Parquet joueur et les deux groupes Zarr de **la même partition**. Le Sample change les `obs_index` lors du découpage. `first_observation + obs_index` donne la position dans le manifeste parent actuel. |
| Temps | `pts_ms` et `timestamp_seconds` indiquent le temps de présentation depuis le début de la vidéo de la mi-temps. Les images successives sont espacées de 40 ms. |

Quand on réunit plusieurs partitions ou téléchargements, la clé source reste la référence. Les manifestes conservent les cardinalités, les empreintes des fichiers et l’empreinte de l’ordre des paires `(file_name, detection_id)` encodées comme entiers 64 bits little-endian. `mesh_files`, dans le Sample, référence les fichiers attendus dans le complément MHR. `sam_signature` identifie le cache d’inférence de la mi-temps, entrées incluses.

## Tables Parquet

| Fichier | Granularité | Champs |
| --- | --- | --- |
| `frames.parquet` | Une ligne par image | `file_name`, `pts_ms`, `timestamp_seconds`, `width`, `height`, `clip`, `video` (nom source), `camera_index` (position locale dans la table caméra). |
| `cameras/broadcast.parquet` | Une ligne par image | `K` et `R` sont des matrices 3×3 aplaties par ligne. `t` est une translation de longueur 3 en mètres. `k` contient les cinq coefficients à zéro du modèle pinhole source. `R_source`, `t_source_m` conservent la calibration Ball3D. `homography_image_to_world_ground` applique l’homographie 3×3 depuis l’image entière, puis la division homogène, vers le plan du terrain en mètres. |
| `players/observations.parquet` | Une ligne par joueur ou gardien détecté | Clé et index, boîte `x0, y0, x1, y1` en pixels, `category`, `category_id`, `score` du détecteur, `track_id`, `stitched_track_id`, `tracklet_id`, indicateurs de suivi et champs `clip`, `central`. |
| `players/quality.parquet` | Une ligne par observation, même ordre | Clés, états de calcul, méthode de raffinement, indicateurs, reprojection et vitesse. Voir plus bas. |
| `players/tracklet_index.parquet` | Un résumé par tracklet présent dans la partition | `tracklet_id`, `track_id`, `start_frame`, `end_frame`, `observations`, `span_frames`, `missing_frames`, `start_flags`. Les bornes inclusives et les comptes décrivent le tracklet source et peuvent dépasser la fenêtre du Sample. |
| `players/review_events.parquet` | Un événement suspect par ligne | Identifiant `event_id`, `type`, `signals`, intervalle `start_frame` à `end_frame`, `anchor_frame`, `priority`, `merged_signals` et `detail`. Les références `before_*` et `after_*` gardent les identifiants source. `before_row`, `after_row` et `other_rows` se réfèrent aux positions historiques du tracker. Les références peuvent être hors partition. Les indicateurs `association_split_in_final_tracklets` et `association_alert_within_final_tracklet` distinguent les coupures appliquées des alertes résiduelles. |
| `source_annotations/ball_2d.parquet` | Une ligne par détection de ballon | `file_name`, `detection_id`, `x0, y0, x1, y1` en pixels, `category`, `category_id`, `score`, `segmentation` source. Plusieurs candidats peuvent exister pour une image. |
| `source_annotations/ball_3d.parquet` | Une ligne par observation d’une variante Ball3D | `file_name`, `track_id`, `variant`, `x_dm, y_dm, z_up_dm` source en décimètres, `x_m, y_m, z_m` monde en mètres. `ball3d_triangulated` désigne la triangulation. Les autres variantes identifient les estimations source. |

Dans la table observations, `track_id` vient du suivi continu et `stitched_track_id` du suivi recollé utilisé pour comparaison. `keep_for_inference`, `exclusion_mask` et `recovered_from_stitched` décrivent les décisions du tracker. `jersey_signal` est un indice d’apparence (`-1` inconnu, `0` clair, `1` foncé selon le codage source). `field_x_m` et `field_y_m` sont les pieds de boîte projetés dans le repère horizontal **Ball3D source, avant recentrage**. Pour la position finale dans le repère monde, lire `root_final_world`.

`exclusion_mask` utilise les bits `1` boîte invalide et `2` absence d’identifiant continu. `boundary_flags` et `start_flags` utilisent `1` début de piste, `2` coupure temporelle, `4` saut simultané sur le terrain et dans l’image, `8` changement soutenu d’apparence et `16` alternance courte. `audit_flags` utilise les valeurs `1` alternance, `2` changement d’identité, `4` réactivation, `8` fragmentation, `16` détection supplémentaire, `32` conflit d’identité, `64` fausse détection, `128` détection valide exclue, `256` manque, `512` boîte invalide, `1024` observation non associée. Les valeurs sont combinables.

La table qualité contient les groupes de champs suivants.

| Champs | Signification |
| --- | --- |
| `source_detection_available`, `sam_status`, `sam_inference_success`, `pose_valid`, `camera_valid` | Provenance et validité des entrées ou sorties. `pose_valid` contrôle la finitude des keypoints SAM. |
| `mesh_parameters_valid`, `mesh_valid` | Finitude des paramètres, puis combinaison avec la validité de la pose et l’audit de reconstruction MHR. |
| `geometric_initialization_valid`, `field_converter_prediction_valid`, `prediction_final_valid`, `positive_depth_final` | Validité technique de chaque stade, avec contrôle de profondeur pour la pose finale. |
| `full_temporal_context`, `tcn_prediction_valid`, `rts_changes_root`, `refinement_method` | Support temporel, validité TCN et effet du lissage. Les codes `tcn_resampled_rts`, `tcn_resampled`, `mlp_rts`, `mlp` et `ground_only` indiquent la sortie retenue et, le cas échéant, une modification de racine par RTS. |
| `suspected_id_switch`, `suspected_duplicate`, `suspected_false_detection`, `tracklet_boundary`, `historical_association_split` | Alertes automatiques et frontières dérivées de l’audit du tracking. Les observations et événements gardent leur clé même lorsqu’ils sont signalés. |
| `below_pitch_joint`, `reprojection_*_px`, `root_final_speed_mps`, `rapid_root_displacement` | Au moins un joint sous −0,15 m, écart moyen de reprojection par rapport aux keypoints SAM, vitesse sur images consécutives du même tracklet, et seuil de vitesse supérieur à 20 m/s. La vitesse peut être indéfinie en début de tracklet ou après une coupure. |
| `passes_quality_filter` | Pose, caméra et MHR valides, contexte temporel complet, aucune des trois alertes `suspected_*`, aucun joint plus bas que −0,15 m et reprojection finale ≤ 15 px. |

## Tenseurs Zarr

La première dimension de chaque tenseur est le nombre `N` d’observations de la partition. `obs_index`, `file_name`, `detection_id` sont des vecteurs `int64` de forme `[N]`. Les formes du tableau omettent `N`. Les valeurs manquantes de sorties flottantes peuvent être codées `NaN`. Les tableaux et l’ordre des articulations font partie de `metadata/annotation_schema.json` et `metadata/joint_schema.json`.

| Champ dans `players/poses.zarr` | Forme et unité | Contenu |
| --- | --- | --- |
| `joints_2d` | `[25, 2]`, pixels | BODY25 issus des keypoints SAM dans l’image entière, origine en haut à gauche. |
| `joints_3d_relative` | `[25, 3]`, m | BODY25 centrés sur le bassin, axes caméra. Le bassin est le milieu des hanches BODY25 9 et 12. |
| `valid_joint_mask` | `[25]`, booléen | Finitude conjointe en 2D et 3D relative, sans score de confiance anatomique. |
| `sam_origin_to_hips_camera` | `[3]`, m | Vecteur de l’origine MHR au bassin, dans les axes caméra. Sert à placer les vertices. |
| `root_{stage}_{world,camera}` | `[3]`, m | Position du bassin par stade et par repère. |
| `joints_{stage}_{world,camera}` | `[25, 3]`, m | Articulations placées par stade et par repère. |
| `joints_{stage}_reproj_px`, `root_final_speed_mps` | Scalaire, pixels ou m/s | Indicateurs du raffinement, répétés dans le Parquet qualité. |
| `pred_keypoints_2d`, `pred_keypoints_3d`, `pred_cam_t` | `[70, 2]`, `[70, 3]`, `[3]` | Sorties natives SAM MHR70 en pixels ou mètres et translation native caméra en mètres. |
| `bbox`, `focal_length`, `affine_trans`, `bbox_center`, `bbox_scale`, `img_size` | `[4]`, scalaire, `[2, 3]`, `[2]`, `[2]`, `[2]` | Boîte, focale et paramètres du prétraitement de l’image dans SAM. Le schéma JSON précise le type de chaque tableau. |

Les stades d’export sont `sam_native` (translation native SAM), `ground` (initialisation géométrique), `field_converter` (racine avant le lissage final) et `final` (sortie publiée après raffinement et gestion des replis). Le Sample conserve les tenseurs BODY25 de base, le masque, les poses monde et caméra finales, les racines finales et le décalage du bassin.

| Champ dans `meshes/mhr_parameters.zarr` | Forme `float32` | Contenu |
| --- | --- | --- |
| `shape_params` | `[45]` | Paramètres de forme du corps, utilisés pour reconstruire les vertices. |
| `mhr_model_params` | `[204]` | Paramètres décodés de pose, d’échelle et de mains, utilisés pour reconstruire les vertices. |
| `expr_params` | `[72]` | Paramètres d’expression, utilisés pour reconstruire les vertices. |
| `pred_pose_raw`, `global_rot`, `body_pose_params`, `hand_pose_params`, `scale_params` | `[266]`, `[3]`, `[133]`, `[108]`, `[28]` | Sorties SAM supplémentaires conservées dans Full dataset. |
| `pred_joint_coords`, `pred_global_rots` | `[127, 3]`, `[127, 3, 3]` | Coordonnées et rotations internes du rig MHR, distinctes des sorties BODY25 et MHR70. |

Le complément du Sample contient les trois entrées de reconstruction, les clés et `meshes/faces.npy`, qui donne les indices des triangles. Le manifeste pinne le SHA-256 du modèle TorchScript et celui de la topologie. La reconstruction produit **18 439 vertices** et **36 874 triangles** par mesh. Les vertices ne sont créés que lors de la reconstruction.

## Repères et reprojection

Les axes monde sont en **mètres**. Le sol est à `Z = 0` et `+Z` pointe vers le haut. L’origine approximative est le centre du terrain. Les coordonnées camera suivent OpenCV, avec `+Z` vers l’avant. Pour des vecteurs colonnes, `X_camera = R @ X_world + t`. Les pixels résultent de `K @ X_camera`, suivi de la division par la profondeur. Pour une matrice de points en lignes, le retour vers le monde est `(X_camera - t) @ R`.

Dans les zones où les valeurs sont disponibles, le ballon triangulé peut différer localement d’environ une image du broadcast. Les indices officiels sont conservés. Le passage des décimètres source au repère monde est `x_m = x_dm / 10 - 57.58`, `y_m = 39.08 - y_dm / 10`, `z_m = z_up_dm / 10`. `metadata/pitch.json` conserve les dimensions 105 × 68 m et la transformation de la calibration source. [Spécification Ball3D](https://github.com/lukaszgrad/ball3d/blob/main/DATA.md)
