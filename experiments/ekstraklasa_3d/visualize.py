"""Render scientific overlays, a rotatable metric scene, and root trajectories."""

import argparse
import json
import os
import time

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .audit import pitch_lines
from .common import BOX, DEFAULT_CONFIG, load_config, quantiles, write_atomic, write_json
from .dataset import Dataset
from .gather import target_directory
from .mesh_tools import Meshes, STAGES, camera_record
from .place import project_camera
from .video import frames, packet_timestamps

BONES = np.array([
    [0,1],[0,15],[0,16],[15,17],[16,18],[1,2],[2,3],[3,4],[1,5],[5,6],[6,7],[1,8],
    [8,9],[9,10],[10,11],[11,22],[22,23],[11,24],[8,12],[12,13],[13,14],[14,19],[19,20],[14,21],
])
LABELS = {"sam_native": "SAM natif", "ground": "Initialisation sol",
          "field_converter": "Field Converter", "final": "Sortie finale"}
COLORS = {"ground": "#808080", "field_converter": "#d07417", "final": "#157a87"}


def polylines(im, xy, segments, color, closed=False):
    points = xy[segments]
    height, width = im.shape[:2]
    reasonable = np.isfinite(points).all(axis=(1,2)) & (np.abs(points) < 4*max(height,width)).all(axis=(1,2))
    if reasonable.any():
        grid = np.rint(points[reasonable]).astype(np.int32)
        cv2.polylines(im, list(grid), closed, color, 1, cv2.LINE_AA)


def overlay(dataset, meshes, frame, image, ball, focus=None):
    rows = dataset.index(frame=frame)
    pose = dataset.poses
    if not len(rows):
        raise ValueError(f"No source observations on rendered frame {frame}")
    obs = dataset.observations.iloc[rows]
    quality = dataset.quality.iloc[rows]
    keep_mesh = quality.mesh_valid.to_numpy(dtype=bool)
    vertex_rows = rows[keep_mesh]
    relative = meshes.relative(vertex_rows)
    faces = meshes.faces[::19]
    K, R, t = camera_record(dataset.cameras.loc[frame])
    ball_pix = project_camera((ball @ R.T + t)[None], K)[0] if ball is not None else None
    size = (640, 360)
    origin = np.zeros(2, dtype=int)
    if focus is not None:
        box = obs.set_index("detection_id").loc[focus, BOX].to_numpy(dtype=float)
        cx, cy = np.mean(box.reshape(2,2), axis=0)
        height = max(100, (box[3]-box[1])*2.4)
        width = height * size[0] / size[1]
        x0,y0 = np.maximum(0, [int(cx-width/2), int(cy-height/2)])
        x1,y1 = np.minimum([image.shape[1],image.shape[0]], [int(cx+width/2),int(cy+height/2)])
        origin = np.array([x0,y0])
        image = image[y0:y1,x0:x1]
    scale = np.array(size) / (image.shape[1], image.shape[0])
    base = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    tiles = []
    detected = (pose["joints_2d"].oindex[rows] - origin) * scale
    for name in STAGES:
        layer = base.copy()
        mesh_layer = base.copy()
        camera, _, _ = meshes.place_frame(frame, vertex_rows, relative, name)
        projected_mesh = (project_camera(camera, K) - origin) * scale
        for uv in projected_mesh:
            polylines(mesh_layer, uv, faces, (25, 167, 229), True)
        layer = cv2.addWeighted(layer, .57, mesh_layer, .43, 0)
        joints = pose[f"joints_{name}_camera"].oindex[rows]
        projected = (project_camera(joints, K) - origin) * scale
        for row, det, shape, flag in zip(obs.itertuples(), detected, projected, quality.itertuples()):
            if all(np.isfinite([row.x0, row.y0, row.x1, row.y1])):
                a = tuple(np.rint(([row.x0, row.y0] - origin) * scale).astype(int))
                b = tuple(np.rint(([row.x1, row.y1] - origin) * scale).astype(int))
                warning = flag.suspected_id_switch or flag.suspected_duplicate or flag.suspected_false_detection
                color = (45,140,255) if row.detection_id == focus else (70,70,230) if warning else (220,220,220)
                cv2.rectangle(layer, a, b, color, 2 if row.detection_id == focus else 1)
                if name == "final":
                    cv2.putText(layer, str(row.tracklet_id), a, cv2.FONT_HERSHEY_SIMPLEX, .33, (255,255,255), 1, cv2.LINE_AA)
            polylines(layer, shape, BONES, (70,230,110))
            for u, v in det[np.isfinite(det).all(axis=-1)]:
                if 0 <= u < size[0] and 0 <= v < size[1]:
                    cv2.circle(layer, (int(u),int(v)), 1, (220,100,255), -1, cv2.LINE_AA)
        if ball_pix is not None and np.isfinite(ball_pix).all():
            point = (ball_pix-origin)*scale
            if (point >= 0).all() and (point < size).all():
                cv2.circle(layer, tuple(np.rint(point).astype(int)), 3, (85, 100, 255), -1)
        cv2.rectangle(layer, (9,10), (318,38), (22,22,22), -1)
        cv2.putText(layer, f"{LABELS[name]}  |  frame {frame}", (16,29), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (245,245,245), 1, cv2.LINE_AA)
        tiles.append(layer)
    return np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))


def scene(dataset, meshes, frame, ball, path):
    import plotly.graph_objects as go

    K, R, t = camera_record(dataset.cameras.loc[frame])
    camera = -t @ R
    rows = dataset.index(frame=frame)
    rows = rows[dataset.quality.mesh_valid.to_numpy()[rows]]
    vertices = meshes.relative(rows)
    _, world, _ = meshes.place_frame(frame, rows, vertices, "final")
    figure = go.Figure()
    for line in pitch_lines(105,68):
        figure.add_trace(go.Scatter3d(x=line[:,0], y=line[:,1], z=line[:,2], mode="lines",
                                     line={"color": "#647f75", "width": 4}, showlegend=False, hoverinfo="skip"))
    data = dataset.observations.iloc[rows]
    faces = meshes.faces
    for vert, row in zip(world, data.itertuples()):
        if not np.isfinite(vert).all():
            continue
        colour = "#9b5075" if row.jersey_signal == 1 else "#98b6cc"
        vert = np.round(vert, 3)
        figure.add_trace(go.Mesh3d(x=vert[:,0],y=vert[:,1],z=vert[:,2],i=faces[:,0],j=faces[:,1],k=faces[:,2],
                                   name=f"Piste {row.tracklet_id}", color=colour, flatshading=True,
                                   hovertemplate=f"Piste {row.tracklet_id}, détection {row.detection_id}<extra></extra>",
                                   showlegend=False))
    if ball is not None and np.isfinite(ball).all():
        figure.add_trace(go.Scatter3d(x=[ball[0]], y=[ball[1]], z=[ball[2]], mode="markers",
                                     marker={"size": 6, "color": "#dc4e37"}, name="Ballon Ball3D"))
    figure.add_trace(go.Scatter3d(x=[camera[0]], y=[camera[1]], z=[camera[2]], mode="markers",
                                 marker={"size": 4, "color": "#062c55", "symbol": "diamond"}, name="Caméra broadcast"))
    optics = R.T @ np.array([0.,0.,1.])
    tip = camera + 16*optics
    figure.add_trace(go.Scatter3d(x=[camera[0],tip[0]], y=[camera[1],tip[1]], z=[camera[2],tip[2]], mode="lines",
                                 line={"width":3, "color":"#062c55"}, showlegend=False))
    settings = [
        ("Perspective", [1.35,-1.7,.95], [0,0,1]),
        ("Aérienne", [0,0,2.6], [0,1,0]),
        ("Latérale", [0,-2.5,.15], [0,0,1]),
        ("Côté broadcast", [camera[0]/52,-2.3,camera[2]/33], [0,0,1]),
    ]
    buttons = [
        {"label": label, "method": "relayout",
         "args": [{"scene.camera": {"eye": dict(zip("xyz", eye)), "up": dict(zip("xyz", up))}}]}
        for label, eye, up in settings
    ]
    figure.update_layout(title=f"Ekstraklasa-3D · frame {frame} · pseudo-annotations",
                         updatemenus=[{"type": "buttons", "buttons": buttons, "direction": "right", "x": .02, "y": 1.03}],
                         margin={"l":0,"r":0,"t":92,"b":0}, scene={
                             "xaxis_title":"X terrain (m)", "yaxis_title":"Y terrain (m)", "zaxis_title":"Hauteur (m)",
                             "aspectmode":"data", "camera": buttons[0]["args"][0]["scene.camera"],
                         })
    figure.write_html(str(path), include_plotlyjs="directory", full_html=True)


def trajectories(dataset, directory):
    poses = dataset.poses
    table = dataset.observations
    for clip in dataset.frames["clip"].unique():
        clip_rows = dataset.index(clip=clip)
        frequent = table.iloc[clip_rows].tracklet_id.value_counts().head(4).index
        fig, axes = plt.subplots(2, len(frequent), figsize=(3.4*len(frequent),6), constrained_layout=True, squeeze=False)
        for column, track in enumerate(frequent):
            rows = dataset.index(clip=clip, tracklet=track)
            fr = table.file_name.to_numpy()[rows]
            base = fr / dataset.manifest["fps"]
            breaks = np.flatnonzero(np.diff(fr) != 1) + 1
            for key, color in COLORS.items():
                world = poses[f"root_{key}_world"].oindex[rows]
                for i, ids in enumerate(np.split(np.arange(len(rows)), breaks)):
                    x,y,z = world[ids].T
                    axes[0,column].plot(x,y,".-",color=color,label=LABELS[key] if i==0 else None)
                    axes[1,column].plot(base[ids],z,".-",color=color)
            axes[0,column].set(title=f"Tracklet {track}", xlabel="X (m)", ylabel="Y (m)", aspect="equal")
            axes[1,column].set(xlabel="Temps vidéo (s)", ylabel="Hauteur de racine (m)")
            axes[1,column].axhline(0,color="black",linewidth=.4)
            for ax in axes[:,column]:
                ax.grid(alpha=.22)
        axes[0,0].legend(fontsize=8, loc="best")
        fig.suptitle(clip.replace("_"," "))
        fig.savefig(directory / f"trajectoires_{clip}.png", dpi=170)
        fig.savefig(directory / f"trajectoires_{clip}.pdf")
        plt.close(fig)


def run(cfg, smoke):
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))))
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    dataset = Dataset(target_directory(cfg, smoke))
    meshes = Meshes(dataset, cfg["sam_model"] / "assets/mhr_model.pt")
    directory = cfg["output"] / "visualizations" / ("smoke" if smoke else "pilot")
    directory.mkdir(parents=True, exist_ok=True)
    ball = pd.read_parquet(dataset.root / "source_annotations/ball_3d.parquet")
    ball = ball[ball.variant.eq("ball3d_triangulated")].set_index("file_name")
    def at(f):
        if f not in ball.index:
            return None
        xyz = ball.loc[f, ["x_m","y_m","z_m"]].to_numpy(dtype=float)
        return xyz if np.isfinite(xyz).all() else None
    quality = dataset.quality.copy()
    quality["clip"] = dataset.observations["clip"].to_numpy()
    quality["spotlight"] = (quality.suspected_duplicate * 2 + quality.suspected_id_switch * 3 +
                            quality.suspected_false_detection * 2 + quality.below_pitch_joint +
                            (quality.reprojection_final_px > 12))
    if "rapid_root_displacement" in quality:
        quality["spotlight"] += quality.rapid_root_displacement
    write_atomic(directory / "cas_a_examiner.csv", lambda path: quality.sort_values(
        ["spotlight","reprojection_final_px"], ascending=False).head(30).to_csv(path,index=False))
    pts = packet_timestamps(cfg)
    counts = {}
    for clip in cfg["clips"]:
        label = clip["name"]
        clip_frames = dataset.frames.loc[dataset.frames["clip"].eq(label), "file_name"].to_numpy()
        if not len(clip_frames):
            continue
        candidate = quality[quality["clip"].eq(label)].sort_values(["spotlight","reprojection_final_px"],ascending=False).iloc[0]
        anchor = int(clip_frames[len(clip_frames)//2])
        preview = {anchor, int(candidate.file_name)}
        spans = [(int(f), int(f)+1) for f in clip_frames] if smoke else [(clip["start"], clip["stop"])]
        counts[label] = 0
        video_path = directory / f"{label}.mp4"
        def render(destination):
            writer = None if smoke else cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), cfg["fps"], (1280,720))
            if writer is not None and not writer.isOpened():
                raise OSError("Cannot open the pilot video encoder")
            try:
                for a,b in spans:
                    for f, _, bgr in frames(cfg, a, b, pts):
                        image = overlay(dataset, meshes, f, bgr, at(f))
                        counts[label] += 1
                        if writer is not None:
                            writer.write(image)
                        if f in preview:
                            cv2.imwrite(str(directory / f"{label}_{f}.jpg"), image)
            finally:
                if writer is not None:
                    writer.release()
        if smoke:
            render(None)
        else:
            write_atomic(video_path, render)
            video = cv2.VideoCapture(str(video_path))
            try:
                if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(clip_frames):
                    raise ValueError(f"Incorrect number of rendered frames in {video_path}")
            finally:
                video.release()
        scene(dataset, meshes, anchor, at(anchor), directory / f"scene_{label}.html")
        selected_frame = int(candidate.file_name)
        _, _, original = next(frames(cfg, selected_frame, selected_frame+1, pts))
        focus = int(candidate.detection_id)
        failed = overlay(dataset, meshes, selected_frame, original, at(selected_frame), focus=focus)
        cv2.imwrite(str(directory / f"audit_{label}_{selected_frame}_{focus}.jpg"), failed)
    trajectories(dataset, directory)
    write_json(directory / "rendering.json", {"seconds": time.perf_counter()-start, "frames": counts,
                                               "mesh_rendering": "wireframe every nineteenth triangle; 3D HTML uses full topology",
                                               "colors_video": {"wireframe_mesh": "yellow", "keypoints_sam_2d": "magenta",
                                                                "projected_3d_skeleton": "green", "warning_box": "red"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(load_config(args.config), args.smoke)
