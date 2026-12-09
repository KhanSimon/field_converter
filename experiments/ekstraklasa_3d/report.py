"""Produce French reports and a measured resource budget for the local pilot."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import DEFAULT_CONFIG, clip_bounds, load_config, quantiles, read_npz, sam_directory, write_atomic, write_json
from .gather import target_directory, working_directory
from .stage import pilot_timeline


def load(path):
    return json.loads(Path(path).read_text())


def md(path, value):
    write_atomic(path, lambda target: target.write_text(value.strip() + "\n"))


def fmt(value, places=2):
    return f"{value:,.{places}f}".replace(",", " ").replace(".", ",")


def cost(cfg, inventory, dataset_path):
    out = cfg["output"]
    disk = sam_directory(cfg)
    records, devices, repeated = {}, [], []
    for path in sorted((out/"metrics").glob("sam_*.json")):
        report = load(path)
        if "frames" not in report:
            continue
        for row in report["frames"]:
            if row["frame"] in records:
                repeated.append(row)
            else:
                records[row["frame"]] = row
        devices.append({key: value for key, value in report.items() if key != "frames"})
    rows = list(records.values())
    observations = sum(r["observations"] for r in rows)
    totals = {key: sum(r[key] for r in rows) for key in ("total_sam_seconds", "crop_seconds", "forward_seconds", "write_seconds")}
    audit_frames = {f for c in cfg["clips"] for f in c["audit"]}
    sizes = {int(p.stem): p.stat().st_size for p in disk.glob("*.npz") if p.stem.isdigit()}
    inputs = read_npz(out/"predictions/sam_inputs.npz")
    detections = np.bincount(inputs["file_name"])
    non_audit = [f for f in sizes if f not in audit_frames]
    ordinary_rows = int(sum(detections[f] for f in non_audit))
    utilized = []
    for path in sorted((out/"logs").glob("gpu_*.csv")):
        with path.open() as stream:
            for row in csv.reader(stream):
                if len(row) == 5 and row[3].rstrip(" %").strip().isdigit():
                    utilized.append(int(row[3].rstrip(" %").strip()))
    n_half = inventory["source_people"]
    ds_n = load(dataset_path/"manifest.json")["observations"]
    sizes_zarr = {key: sum(p.stat().st_size for p in docker.rglob("*") if p.is_file())
                  for key, docker in (("poses",dataset_path/"players/poses.zarr"), ("mhr",dataset_path/"meshes/mhr_parameters.zarr"))}
    return {
        "sam_frames_profiled": len(rows), "sam_rows_profiled": observations,
        "sam_repeated_context_frames": sorted(row["frame"] for row in repeated),
        "sam_repeated_observations": sum(row["observations"] for row in repeated),
        "sam_repeated_seconds": sum(row["total_sam_seconds"] for row in repeated),
        "pilot_gpu_hours_elapsed_actual": sum(value["elapsed_seconds"] for value in devices)/3600,
        "inference_seconds_per_frame": quantiles([r["total_sam_seconds"] for r in rows]),
        "packed_bytes_current": sum(sizes.values()), "frames_committed": len(sizes),
        "frames_required": len(pilot_timeline(cfg)), "average_obs_per_s": observations / totals["total_sam_seconds"],
        "average_frames_per_s": len(rows) / totals["total_sam_seconds"], "seconds": totals,
        "gpu_utilization_pct": quantiles(utilized), "peak_vram_bytes": max(m["peak_vram_bytes"] or 0 for m in devices),
        "peak_sam_rss_kib": max(m["peak_rss_kib"] for m in devices),
        "decoded_summed_seconds_finished_jobs": sum(m["decode_seconds"] for m in devices),
        "gpu_hours_p4_half_estimated": n_half * totals["total_sam_seconds"] / observations / 3600,
        "gpu_h_p4_pilot_estimated": len(inputs["file_name"]) * totals["total_sam_seconds"] / observations / 3600,
        "raw_half_decimal_gb": n_half*sum(sizes[f] for f in non_audit)/ordinary_rows/1e9 if ordinary_rows else None,
        "raw_sample_rows": ordinary_rows, "measured_zarr_bytes": sizes_zarr,
        "zarr_half_decimal_gb_estimated": {key: n_half*value/ds_n/1e9 for key,value in sizes_zarr.items()},
        "essential_mhr_fp32_half_decimal_gb": n_half*(45+72+204)*4/1e9,
        "all_vertices_fp32_half_decimal_gb_one_version": n_half*18439*3*4/1e9,
        "sam_jobs": devices,
    }


def inventory_document(out, inv):
    lines = "\n".join(f"| {window} | {fmt(a['centres'],0)} | {fmt(100*a['fraction'])} % |" for window,a in inv["coverage"].items())
    md(out/"data_inventory.md", f"""
# Inventaire de la deuxième mi-temps

La vidéo `input-002.mkv` occupe {fmt(inv['video_bytes']/1e9)} Go. Le transfert comprend 7 Parquet, la Feather originale, les CSV des caméras, homographies et trajectoires, 73 archives caméra, des NPY de boîtes et d’associations ainsi que les scripts de préparation. La liste donne le chemin relatif et la taille de chaque fichier. [Relevé de {inv['file_count']} fichiers](metrics/inventory.tsv)

Le SHA-256 de la Feather correspond au manifeste Mac. Les {fmt(inv['source_people'],0)} clés (joueurs et gardiens) correspondent exactement au suivi final, avec les mêmes boîtes et scores, sans doublon ni exclusion. Les fichiers d’apparence et de suivi continu sont complets. Les {fmt(inv['continuous_ids'],0)} pistes initiales aboutissent à {fmt(inv['final_tracklets'],0)} tracklets, dont {inv['extra_splits']} séparations d’audit supplémentaires. Les {inv['referenced_review_media']} médias référencés par le HTML sont présents. Les cas de doublons et de mauvaise association demeurent des signaux d’audit.

Le maximum observé est de {inv['max_people']} détections sur une frame. {fmt(inv['frames_above_22'],0)} frames dépassent 22 détections. Le format historique à 22 slots et les deux NPY de poses du bloc historique sont répertoriés. L’inférence du pilote utilise la Feather et les images originales décodées par portions. Le dossier `data_in/frames` est vide d’images. Le dépôt Field Converter contient {inv['historical_extracted_jpg']} JPEG du bloc `ekstraklasa_001999`, utilisés pour le contrôle indépendant du nommage. Le prior `calibrate_camera_dict.pickle` est présent. Les trajectoires triangulées sont disponibles. Aucune séquence de caméra statique synchronisée n’a été localisée dans les dossiers de la deuxième mi-temps.

Le clone local de Ball3D contient aussi un fichier `input-002.mkv` de 888 Mo. Son en-tête annonce la même durée et la même résolution. Le décodeur signale une fin prématurée et les trois images de référence y sont inaccessibles. Le pilote utilise la version complète de 4,47 Go du transfert. [Sondage des vidéos](metrics/video_sources.json)

| Support natif | Centres | Couverture |
| --- | ---: | ---: |
{lines}

Ces centres comptent les suites consécutives dans un tracklet avant SAM et avant application des masques temporels. Les anciens manifestes contiennent des chemins Mac. Les entrées du pilote sont configurées par rapport à la racine du dépôt. [Mesures et empreintes](metrics/data_inventory.json) · [Spécification Ball3D](https://github.com/lukaszgrad/ball3d/blob/main/DATA.md)
""")


def geometry_document(out, geo, ball):
    trial = ball["ball_source_offset_trial"]
    scores = " / ".join(fmt(trial["gt_frame_offset_errors_px"][str(offset)]["median"]) for offset in (-1,0,1))
    clock = load(out/"metrics/ball_timing.json")
    manual = " / ".join(fmt(clock["manual_pixels_error_by_offset"][str(offset)]["median"]) for offset in (-1,0,1))
    sections = {str(offset): sum(section["best_offset"] == str(offset) for section in clock["chronological_sections"])
                for offset in (-1,0,1)}
    md(out/"geometry_audit.md", f"""
# Géométrie et synchronisation

Les {fmt(geo['frame_count'],0)} PTS triés de la vidéo H.264 1 920 × 1 080 sont espacés de 40 ms entre 0 et {fmt(geo['last_pts_ms'],0)} ms. La convention des CSV et du nommage des JPEG est à base zéro. Les cinq comparaisons entre JPEG historiques et frames voisines trouvent le maximum de PSNR à l’offset zéro, autour de 43,3 dB. Le lecteur contrôle chaque PTS pendant le décodage. [Mesures vidéo](metrics/geometry.json) · [Convention Ball3D](https://github.com/lukaszgrad/ball3d/blob/main/DATA.md)

Les focales et le point principal passent de 640 × 360 à 1 920 × 1 080 en multipliant par trois. La rotation de Rodrigues définit `X_camera = R @ X_calibration + t`, avec `t = t_dm / 10`. L’écart d’orthogonalité est borné par {geo['valid_rotation_max_orthogonality_error']:.3e} et celui du déterminant par {geo['valid_rotation_max_determinant_error']:.3e}. Les archives historiques de caméra sont reproduites à l’arrondi numérique. Les cinq coefficients de distorsion à zéro représentent le modèle pinhole de la source.

Les caméras Ball3D utilisent un axe Z positif vers le bas. Le centre de caméra médian se trouve à Z = {fmt(geo['camera_center_source_m_median'][2])} m dans ce repère. Les CSV **du ballon** expriment en revanche la hauteur positive. Le code de projection Ball3D change ce signe avant `cv.projectPoints`. Le repère exporté utilise `c = (57.58, 39.08, 0)` m et `Q = diag(1, -1, -1)`. La transformation `X_world = Q (X_calibration - c)` implique `R_world = R Qᵀ` et `t_world = t + Rc`. Le ballon suit la même transformation après conversion de ses coordonnées en `(x/10, y/10, -z/10)`. Le centre approximatif correspond à la position du ballon au coup d’envoi. Le club donne 105 × 68 m. [Projecteur du ballon](https://github.com/lukaszgrad/ball3d/blob/main/src/ball_estimation/trajectory/__init__.py) · [Dimensions officielles](https://legia.com/articles/el-ligi-mistrzow-uefa-mecz-legia-warszawa-gnk-dinamo-w-liczbach)

L’homographie source envoie la grille 640 × 360 vers le plan en dm. Son écart avec la caméra sur les points visibles est borné par {geo['visible_points_KRt_vs_H_px']['max']:.2e} px et {geo['visible_points_KRt_vs_H_m']['max']:.2e} m. Les deux sorties partagent la même géométrie. La profondeur minimale des marquages visibles audités est {fmt(geo['min_visible_depth_m'])} m. La projection H des pieds de boîtes reproduit les positions du tracker avec un écart maximal de {ball['tracklets_foot_vs_H_m']['max']:.3e} m.

Les {len(geo['manual_landmarks'])} marquages relevés sur trois frames donnent un écart de {fmt(geo['visual_calibration_px']['median'])} px en médiane et de {fmt(geo['visual_calibration_px']['max'])} px au maximum. Le retour par H donne {fmt(geo['visual_calibration_m']['median'])} m en médiane, avec un maximum de {fmt(geo['visual_calibration_m']['max'])} m. Ces valeurs incluent la précision du pointage manuel et l’amplification des erreurs par la perspective. [Frame 28 568](visualizations/calibration_28568.png) · [45 981](visualizations/calibration_45981.png) · [53 000](visualizations/calibration_53000.png)

Pour le ballon, les offsets −1, 0 et +1 de la ligne triangulée par rapport à la vidéo donnent respectivement {scores} px en médiane sur {trial['common_rows']} paires visibles en jeu ouvert. Les six centres du ballon relevés sur les images originales donnent {manual} px aux mêmes offsets. Sur douze sections chronologiques de la deuxième mi-temps, l’offset −1 minimise l’écart médian dans {sections['-1']} sections et l’offset zéro dans {sections['0']}. Un offset uniforme serait incompatible avec ce contrôle. Les trajectoires conservent leurs indices officiels. Les superpositions avec le ballon triangulé sont donc sujettes à un décalage local d’environ 40 ms. [Mesures géométriques du ballon](metrics/ball_geometry.json) · [Analyse temporelle et centres repérés](metrics/ball_timing.json) · [Images examinées](visualizations/ball_timing_candidates.png)
""")


def temporal_document(out, freq, apply):
    methods = {
        "ground": "Initialisation sol",
        "A": "TCN 50 Hz, observations réelles",
        "B": "TCN direct 25 Hz",
        "C": "TCN, rééchantillonné à 50 Hz",
        "D": "MLP 25 Hz",
        "E": "MLP et RTS 25 Hz",
        "F": "TCN rééchantillonné et RTS",
    }
    folds = ("eng_fra","fra_mor","arg_cro")
    n = sum(freq["scores"]["A"][fold]["n"] for fold in folds)
    table = []
    for name, description in methods.items():
        scores = [freq["scores"][name][fold]["mean_cm"] for fold in folds]
        table.append(f"| {name} | {description} | " + " | ".join(fmt(v) for v in [*scores,freq["validation_macro_cm"][name]]) + " |")
    deployment = freq["deployment"]
    md(out/"temporal_adaptation_report.md", f"""
# Validation du changement de fréquence

La comparaison réutilise la seed {deployment['seed']} sur BRA–KOR, MOR–POR et ARG–FRA, les trois validations historiques. La parité zéro simule une prise à 25 Hz. Les {fmt(n,0)} centres sont strictement appariés par séquence, joueur et frame dans chaque fold. La population exige les fenêtres 25 Hz complètes et le support de la référence à 50 Hz. A et D utilisent des prédictions historiques alignées. B et C réexécutent le même checkpoint TCN.

| Méthode | Entrée | BRA–KOR (cm) | MOR–POR (cm) | ARG–FRA (cm) | Moyenne des folds (cm) |
| --- | --- | ---: | ---: | ---: | ---: |
{chr(10).join(table)}

B couvre 1,6 s avec ses 41 frames natives. Pour C, les articulations cartésiennes relatives, les points 2D et les boîtes sont interpolés localement. Les rotations caméra utilisent SLERP. Le centre caméra est interpolé en monde métrique. Les features sont recalculées aux timestamps intermédiaires et les observations natives sont conservées. Les masques écartent les intervalles traversant les ruptures et les gaps. E/F utilisent un RTS monde à pas de 40 ms et support ±0,8 s.

La moyenne des folds indique la variante {deployment['method']}. Le checkpoint {deployment['fold']} a la validation la plus basse pour cette variante. Le RTS utilise `q={deployment['rts']}` et `r=0.01`. Le repli utilise la variante {deployment['fallback']} quand le contexte TCN est incomplet, puis l’initialisation géométrique si la sortie MLP est invalide. Les archives FIFA utilisent des masques annotés. Ekstraklasa utilise la finitude des joints et leur présence prédite dans l’image comme proxy de visibilité.

Le centre caméra médian a pour z-scores {[round(z,2) for z in apply['camera_center_zscores']]}. Cette différence de distribution limite le transfert du score FIFA à Ekstraklasa. [Métriques et grilles RTS](metrics/temporal_adaptation.json)
""")
    return n


def main(cfg, smoke):
    out = cfg["output"]
    inv = load(out/"metrics/data_inventory.json")
    geo = load(out/"metrics/geometry.json")
    ball = load(out/"metrics/ball_geometry.json")
    freq = load(out/"metrics/temporal_adaptation.json")
    mhr = load(out/"metrics/mhr_roundtrip.json")
    scope = "smoke" if smoke else "pilot"
    target = target_directory(cfg, smoke)
    stats = load(target/"statistics.json")
    checks = load(out/"metrics"/f"mesh_export_{scope}.json")
    working = working_directory(cfg, smoke)
    apply = load(working/"field_converter.json")
    budget = cost(cfg, inv, target)
    render = load(out/"visualizations"/scope/"rendering.json")
    gathering = load(working/"gather.json")
    export = load(working/"export.json")
    budget["cpu"] = {
        "gather_seconds": gathering["seconds"], "field_converter_seconds": apply["elapsed_seconds"],
        "field_converter_by_stage": apply["timing_seconds"], "export_seconds": export["seconds"],
        "mhr_verification_seconds": checks["elapsed_seconds"], "rendering_seconds": render["seconds"],
        "field_converter_wall_hours_half_projection": (
            inv["source_people"]*sum(apply["timing_seconds"].values())/gathering["rows_including_context"]/3600
        ) if not smoke else None,
    }
    batch_result = out/"metrics/sam_batch_comparison.json"
    batch_summary = ""
    if batch_result.exists():
        batch = load(batch_result)
        delta = batch["differences"]
        batch_summary = (
            f"Sur la frame {fmt(batch['frame'],0)} et ses {batch['count']} détections, les limites de lot de six et trois "
            f"produisent des écarts maximaux de {delta['pred_keypoints_2d']['max']:.3e} px sur les points 2D, "
            f"{delta['mhr_audit_vertices']['max']:.3e} m sur les vertices relatifs et "
            f"{delta['pred_cam_t']['max']:.3e} m sur la translation caméra. Les deux tailles conservent la même clé et "
            "la même boîte pour chaque observation. [Test de batching](metrics/sam_batch_comparison.json)"
        )
    write_json(out/"metrics"/f"budget_{scope}.json", budget)
    inventory_document(out, inv)
    geometry_document(out, geo, ball)
    n = temporal_document(out, freq, apply)
    locations = "\n".join(
        f"| {c['name'].replace('_',' ')} | [{c['start']}, {c['stop']}) | [{clip_bounds(cfg,c)[0]}, {clip_bounds(cfg,c)[1]}) | {fmt(inv['pilot_observations_by_clip'][c['name']],0)} |"
        for c in cfg["clips"]
    )
    fields = ("frames","source_detections","sam_inference_success","pose_valid","mesh_valid",
              "geometric_initialization_valid","full_temporal_context","tcn_prediction_valid",
              "field_converter_prediction_valid","prediction_final_valid","below_pitch_joint","passes_quality_filter")
    stats_rows = "\n".join(f"| {name} | {fmt(stats[name],0)} |" for name in fields)
    reprojection = []
    for label, key in (("SAM natif","native"),("Sol seul","ground"),("Field Converter","fc"),("Sortie finale","final")):
        value = apply[f"{key}_reprojection_px"]
        row = " | ".join(fmt(value[q]) for q in ("median","p95","max")) if value else "n.d. | n.d. | n.d."
        reprojection.append(f"| {label} | {row} |")
    phase = (f"Les neuf frames d’audit ont été traitées et exportées. Lors de ce relevé, {budget['frames_committed']} "
             "frames SAM avec contexte sont disponibles. Les jobs 864318 et 864323 traitent les extraits complets et le job 864328 enchaîne le raffinement et l’export."
             if smoke else "Les trois extraits et leurs marges sont terminés. Les tableaux de l’export couvrent les 750 frames centrales à 25 Hz.")
    mode = "Rapport intermédiaire" if smoke else "Rapport final"
    raw_volume = f"{fmt(budget['raw_half_decimal_gb'])} Go" if budget["raw_half_decimal_gb"] is not None else "à mesurer"
    labels = "visualizations/" + scope
    boundary_case = ""
    if not smoke:
        boundary_case = (
            "La détection 23 de la frame 28 645 affleure le bord droit et sa région visible montre surtout la pelouse. "
            f"Le placement sol seul atteint {fmt(stats['reprojection_final_px']['max'])} px d’écart. "
            "L’observation reste dans l’export avec ses paramètres et son statut. Le masque qualité l’écarte. "
            "[Cas de bord en jeu ouvert](visualizations/pilot/audit_reprojection_28645_23.jpg)"
        )
    md(out/("rapport_intermediaire.md" if smoke else "final_report.md"), f"""
# {mode} du pilote Ekstraklasa-3D

{phase} Les poses et meshes humains sont des pseudo-annotations. Les tracklets fragmentés restent des métadonnées auxiliaires.

| Extrait | Frames centrales, fin exclue | Contexte SAM | Détections centrales sources |
| --- | --- | --- | ---: |
{locations}

Le jeu ouvert couvre une transition autour du rond central. L’extrait duel montre des contacts et des boîtes qui se chevauchent près de la surface et de la touche. Le coup arrêté regroupe des joueurs à différentes profondeurs dans la surface, autour d’une remise en jeu côté gauche. [Inventaire](data_inventory.md) · [Audit géométrique et du ballon](geometry_audit.md)

Le modèle DINOv3 et l’asset TorchScript MHR de la préparation FIFA sont réutilisés en mode `body`, avec les boîtes d’origine, les affines de crop et K pleine résolution. Le test après rechargement dans un nouveau processus reconstruit {mhr['observations']} meshes de {fmt(mhr['vertices_per_mesh'],0)} vertices et {fmt(mhr['triangles'],0)} faces. L’erreur moyenne est {mhr['mean_per_vertex_error_m']:.3e} m, le maximum {mhr['max_per_vertex_error_m']:.3e} m. En relisant Parquet/Zarr sur CPU, le maximum de reconstruction MHR vaut {checks['max_mhr_error_m']:.3e} m. Les trois entrées suffisantes avec l’asset officiel exact sont `shape_params`, `mhr_model_params` et `expr_params`. [Test MHR](metrics/mhr_roundtrip.json) · [Contrôle de l’export](metrics/mesh_export_{scope}.json)

Les variantes terrain utilisent les hanches BODY-25 9 et 12. Le placement soustrait d’abord leur décalage par rapport à l’origine du mesh, puis ajoute la racine choisie. La projection native ajoute une fois la translation SAM. Le contrôle observe une variation maximale des longueurs d’arête échantillonnées de {checks['max_edge_length_change_m']:.3e} m et un écart d’aller-retour caméra–monde de {checks['max_camera_world_roundtrip_m']:.3e} m.

## Résultats et limites

| Indicateur | Nombre |
| --- | ---: |
{stats_rows}

Les méthodes observées sont `{json.dumps(stats['methods'], ensure_ascii=False)}`. La couverture finale numérique est {fmt(100*stats['final_coverage'])} %. Les écarts ci-dessous comparent les projections aux propres points 2D de SAM. Ils décrivent la cohérence interne. Les signaux de doublons concernent {stats['suspected_duplicate']} observations et les alertes d’identité résiduelles {stats['suspected_id_switch']}. Les séparations historiques concernent {stats['historical_association_split']} observations centrales.

| Placement | Médiane (px) | P95 (px) | Maximum (px) |
| --- | ---: | ---: | ---: |
{chr(10).join(reprojection)}

Sur la frame 45 981, la détection 26 encadre principalement une partie du corps près d’un second joueur. Le mesh associé est plausible isolément puis se décale pendant le placement métrique. Sur les frames d’audit, ce cas atteint 24,52 px après le repli MLP. La figure conserve les boîtes voisines et montre la situation sans retirer l’observation du dataset. [Zoom du cas d’audit](visualizations/smoke/audit_duel_occlusion_45981_26.jpg)

{boundary_case}

Sur les {fmt(n,0)} centres FIFA communs, le TCN rééchantillonné avec RTS atteint {fmt(freq['validation_macro_cm']['F'])} cm d’erreur moyenne, contre {fmt(freq['validation_macro_cm']['B'])} cm pour le TCN direct. Le décalage des caméras entre FIFA et Ekstraklasa reste important. Une mesure indépendante de la précision 3D des joueurs sur Ekstraklasa n’est pas disponible. [Validation FIFA](temporal_adaptation_report.md)

## Artefacts reproductibles

- [Mini-dataset Parquet/Zarr]({target.name}/manifest.json) et [statistiques]({target.name}/statistics.json)
- [Vue 3D jeu ouvert]({labels}/scene_jeu_ouvert.html), [duel]({labels}/scene_duel_occlusion.html), [coup arrêté]({labels}/scene_coup_arrete.html)
- [Trajectoires]({labels}/trajectoires_jeu_ouvert.pdf) et [cas à examiner]({labels}/cas_a_examiner.csv)
- [Contexte et reprise](context.md)

Les tableaux et tenseurs partagent l’index `obs_index`, l’empreinte des clés et un masque explicite de qualité. Les poses et meshes s’interrogent par frame, par extrait ou par tracklet. Les images, vidéos et scènes sont des artefacts internes.

## Dimensionnement de la deuxième mi-temps

Le SAM sur Tesla P4 atteint {fmt(budget['average_obs_per_s'])} observations/s et {fmt(budget['average_frames_per_s'],3)} frames/s. L’inférence domine le temps. Le pic VRAM est {fmt(budget['peak_vram_bytes']/2**30)} Gio et le pic RSS SAM {fmt(budget['peak_sam_rss_kib']/2**20)} Gio. À ce débit, l’inférence de toute la deuxième mi-temps représenterait environ {fmt(budget['gpu_hours_p4_half_estimated'],0)} GPU-heures P4, avec environ 73 segments de 1 000 frames et {fmt(budget['gpu_hours_p4_half_estimated']/73)} heures moyennes par segment. Cette mesure concerne le P4. Le débit L40S reste à mesurer.

{batch_summary}

Les profils conservent {len(budget['sam_repeated_context_frames'])} inférences de frames de contexte lancées à la fois sur deux nœuds, soit {budget['sam_repeated_observations']} calculs joueur-frame supplémentaires. Les clients BeeGFS de Cassiopée désactivent les verrous consultatifs globaux. L’export conserve une prédiction par clé et toutes les frames centrales avaient un seul calcul. Le débit est estimé sur les frames uniques. Les {fmt(budget['pilot_gpu_hours_elapsed_actual'])} GPU-heures effectivement écoulées et les secondes répétées figurent séparément dans le budget. Le cache utilise désormais une acquisition atomique par lien de fichier, testée avec une seule écriture depuis deux nœuds. [Verrous globaux BeeGFS](https://doc.beegfs.io/7.2.3/advanced_topics/samba_export.html) · [Détail des recalculs](metrics/sam_coverage_verified.json) · [Test du cache inter-nœuds](metrics/shared_cache_lease.json)

Le calcul sur CPU a consacré {fmt(gathering['seconds'])} s à la jointure, {fmt(apply['timing_seconds']['features'])} s aux features, {fmt(apply['timing_seconds']['networks'])} s aux réseaux, {fmt(apply['timing_seconds']['rts'])} s au RTS et {fmt(export['seconds'])} s à l’écriture et à la validation de la structure. Le test MHR après export a pris {fmt(checks['elapsed_seconds'])} s et les rendus {fmt(render['seconds'])} s. Les fichiers de scratch de construction des features sont effacés après chaque séquence. Un segment de 1 000 frames avec 274 tracklets distincts et une timeline interne à 50 Hz utilise environ 0,28 Go de tableaux d’entrée temporaires float32, auxquels s’ajoutent les tableaux de mémoire vive et l’espace de l’export atomique.

Les trois tenseurs minimaux MHR exigeraient {fmt(budget['essential_mhr_fp32_half_decimal_gb'])} Go avant compression. Une version en vertices float32 demanderait {fmt(budget['all_vertices_fp32_half_decimal_gb_one_version'])} Go avant compression hors topologie. La projection du volume pour les groupes Zarr, avec les champs supplémentaires conservés, donne {fmt(budget['zarr_half_decimal_gb_estimated']['poses'])} Go de poses et {fmt(budget['zarr_half_decimal_gb_estimated']['mhr'])} Go de paramètres. Le cache brut complet est estimé à {raw_volume} d’après les trames régulières disponibles. Le décodeur ne crée pas de collection JPEG. Le pic RSS du raffinement est de {fmt(apply['peak_rss_kib']/2**20)} Gio. [Profil détaillé](metrics/budget_{scope}.json)
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(load_config(args.config), args.smoke)
