# Ekstraklasa-3D

Ekstraklasa-3D rassemble des pseudo-annotations automatiques de joueurs et de gardiens pour les deux mi-temps du match **Legia Warszawa – Piast Gliwice**, joué le 14 décembre 2025. Les poses, meshes, caméras broadcast et trajectoires du ballon sont accessibles sur la timeline native à **25 Hz**. La source Ball3D fournit les détections, la calibration et les annotations du ballon. [Ball3D](https://github.com/lukaszgrad/ball3d/blob/main/DATA.md)

## Couverture

| Périmètre | Images | Observations joueur-image | Tracklets automatiques | Filtre qualité passé |
| --- | ---: | ---: | ---: | ---: |
| Half 1 | 67 900 | 1 412 522 | 3 415 | 1 262 966 (89,41 %) |
| Half 2 | 72 925 | 1 515 732 | 4 156 | 1 353 389 (89,29 %) |
| Match | 140 825 | 2 928 254 | 7 571 | 2 616 355 (89,35 %) |

Les exports contiennent une pose finale valide et des paramètres MHR reconstructibles pour chaque détection source de joueur ou de gardien. Les tracklets sont comptés par mi-temps. Le jeu porte sur un seul match et une seule vue broadcast. Les deux mi-temps sont des partitions temporelles. Une évaluation de la généralisation à d’autres matches, équipes ou caméras demande des données indépendantes.

## Génération et repères

Les deux mi-temps utilisent SAM 3D Body DINOv3 H+ sur NVIDIA L40S, avec un lot maximal de 12, un backbone BF16 et une tête de pose FP32. Les poses locales de SAM sont placées par initialisation géométrique puis par Field Converter avec TCN rééchantillonné et lissage RTS. Un MLP et la racine géométrique assurent le repli selon le contexte et la validité des sorties. Les interpolations de travail du TCN ne sont pas publiées comme nouvelles images. [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)

Le **repère monde est métrique, approximativement centré sur le terrain, avec Z positif vers le haut et le sol à Z = 0**. X suit la longueur du terrain et la ligne de touche proche est du côté Y négatif. Les coordonnées caméra et les pixels ont leurs propres conventions, décrites dans le dictionnaire. Le ballon 3D conserve les lignes et indices officiels de Ball3D. L’audit a relevé des **décalages locaux d’environ une image (40 ms)** par rapport au broadcast. Les offsets préférés varient selon le segment et la mi-temps. Aucun décalage global n’a été appliqué. Utiliser `variant == "ball3d_triangulated"` pour la trajectoire triangulée et conserver les valeurs manquantes comme telles. [Dictionnaire de données](DATA_DICTIONARY.md)

## Limites de la détection et du tracking

**Les détections et le tracking des joueurs sont imparfaits.** Un joueur peut manquer, apparaître deux fois dans la même image, ou être confondu avec une autre personne. Les occultations, les joueurs éloignés et les déplacements rapides peuvent provoquer des ruptures ou des changements d’identité. Un `tracklet_id` représente un segment de suivi automatique au sein d’une mi-temps. Un même joueur peut avoir plusieurs tracklets. L’identité réelle et la correspondance des joueurs entre les mi-temps ne sont pas annotées.

Les contrôles ont signalé **13 379 / 17 367** observations avec un doublon suspect, **882 / 1 169** avec une fausse détection suspecte et **730 / 702** avec un changement d’identité suspect, respectivement pour Half 1 et Half 2. Ces alertes automatiques peuvent se recouper et manquer des défauts. Elles ne constituent ni un inventaire exhaustif ni une mesure de précision ou de rappel. Les colonnes `suspected_*`, `tracklet_boundary` et `review_events.parquet` aident à auditer un extrait. Les lignes signalées sont conservées pour permettre des filtres adaptés à chaque usage.

Les poses, meshes et emplacements humains sont des prédictions. Ils peuvent présenter une articulation mal localisée, une mauvaise profondeur ou une pénétration sous le sol. La reconstruction MHR et la présence d’une pose attestent l’intégrité technique de la sortie. Le filtre `passes_quality_filter` combine des heuristiques, dont la disponibilité du contexte temporel, les alertes d’association, la reprojection sur les keypoints SAM et la hauteur des articulations. Le filtre fournit un sous-ensemble de travail, sans estimation d’erreur anatomique face à une vérité terrain annotée.

## Téléchargements

| Niveau | Contenu |
| --- | --- |
| Sample dataset | 30 secondes de Half 1 pour lire les données et tester l’assemblage. Le paquet local contient les poses et leur complément MHR. |
| Poses only | Poses relatives et monde, racines finales, caméras, ballon, tracklets et indicateurs qualité. |
| Mesh parameters | Paramètres MHR et topologie, à associer aux poses par la clé d’observation. La reconstruction utilise l’asset TorchScript officiel correspondant au SHA-256 du manifeste. |
| Full dataset | Les deux mi-temps et les champs d’audit, sorties intermédiaires et prédictions SAM exportées. |

## Sources et conditions de diffusion

Les annotations, sorties de prétraitement et trajectoires triangulées Ball3D sont distribuées par leurs auteurs sous **CC BY-NC-SA 4.0**. La vidéo broadcast est réservée à l’usage de recherche selon les conditions Ball3D et sa redistribution est interdite. Le Sample contient les annotations et permet une visualisation sur terrain synthétique. Le modèle TorchScript MHR doit être obtenu auprès de Meta sous les conditions applicables. Le paquet préparé ici est destiné au test local. Lors du dépôt public, la fiche devra indiquer les versions, les crédits, le DOI et les conditions par composant des données dérivées. La licence du code est incluse séparément. [Conditions Ball3D](https://github.com/lukaszgrad/ball3d/blob/main/DATA.md#access--license) · [Asset Meta](https://huggingface.co/facebook/sam-3d-body-dinov3) · [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE)
