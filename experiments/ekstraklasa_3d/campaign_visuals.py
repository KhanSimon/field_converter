"""Project reconstructed MHR meshes directly onto short broadcast clips."""

import argparse
import bisect
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from .campaign_config import DEFAULT_CAMPAIGN, half_slug, load_campaign, load_deployment
from .common import sha256, write_atomic, write_json
from .dataset import Dataset
from .mesh_tools import Meshes
from .place import project_camera
from .video import frames, packet_timestamps
from .visualize import polylines


def mesh_frame(dataset, meshes, frame, image, size):
    rows = dataset.index(frame=frame)
    quality = dataset.quality.iloc[rows]
    keep = quality.mesh_valid.to_numpy(dtype=bool) & quality.prediction_final_valid.to_numpy(dtype=bool)
    rows = rows[keep]
    relative = meshes.relative(rows)
    camera, _, K = meshes.place_frame(frame, rows, relative, "final")
    scale = np.array(size) / (image.shape[1], image.shape[0])
    projected = project_camera(camera, K) * scale
    base = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    layer = base.copy()
    colors = ((45, 202, 255), (214, 230, 62))
    for uv, tracklet in zip(projected, dataset.observations.iloc[rows].tracklet_id):
        polylines(layer, uv, meshes.faces[::13], colors[int(tracklet) % len(colors)], closed=True)
    composite = cv2.addWeighted(base, .36, layer, .64, 0)
    cv2.rectangle(composite, (10, 10), (310, 39), (16, 20, 19), -1)
    cv2.putText(composite, f"MHR | image {frame} | {len(rows)} meshes", (19, 30),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1, cv2.LINE_AA)
    return composite, len(rows)


def render(cfg, root, manifest, start, stop, directory):
    directory.mkdir(parents=True, exist_ok=True)
    name = f"meshes_{start:06d}_{stop-1:06d}"
    video_path, preview = (directory/f"{name}.{extension}" for extension in ("mp4", "png"))
    record_path = directory/f"{name}.json"
    if record_path.is_file():
        existing = json.loads(record_path.read_text())
        if (existing["sam_signature"] == manifest["sam_signature"]
                and all((directory/file).is_file() and sha256(directory/file) == digest
                        for file, digest in existing["sha256"].items())):
            return existing
    entries = manifest["shards"]
    ends = [entry["stop_frame"] for entry in entries]
    width = min(cfg["width"], 1280)
    size = (width, round(width * cfg["height"]/cfg["width"]))
    pts = packet_timestamps(cfg)
    per_frame = []

    def write(destination):
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), cfg["fps"], size)
        if not writer.isOpened():
            raise OSError("Cannot open the MP4 encoder")
        previous = -1
        try:
            for frame, _, bgr in frames(cfg, start, stop, pts):
                i = bisect.bisect_right(ends, frame)
                if i != previous:
                    entry = entries[i]
                    dataset = Dataset(root/entry["path"])
                    if (frame < entry["first_frame"] or dataset.manifest["sam_signature"] != manifest["sam_signature"]
                            or frame not in dataset.cameras.index):
                        raise ValueError(f"{frame}: camera or shard provenance differs from the dataset")
                    meshes = Meshes(dataset, cfg["sam_model"]/"assets/mhr_model.pt")
                    previous = i
                composite, count = mesh_frame(dataset, meshes, frame, bgr, size)
                per_frame.append(count)
                writer.write(composite)
                if frame == (start+stop)//2:
                    def save_image(path):
                        if not cv2.imwrite(str(path), composite):
                            raise OSError(f"Cannot write {path}")
                    write_atomic(preview, save_image)
        finally:
            writer.release()
        capture = cv2.VideoCapture(str(destination))
        try:
            if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != stop-start or not capture.read()[0]:
                raise ValueError("The rendered MP4 does not contain the requested frames")
        finally:
            capture.release()

    write_atomic(video_path, write)
    result = {"video": video_path.name, "image": preview.name, "start_frame": start, "stop_frame_exclusive": stop,
              "duration_seconds": (stop-start)/cfg["fps"], "players_rendered": sum(per_frame),
              "fps": cfg["fps"], "sam_signature": manifest["sam_signature"],
              "sha256": {file.name: sha256(file) for file in (video_path, preview)}}
    write_json(record_path, result)
    return result


def run(cfg, start, count):
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))))
    torch.set_num_interop_threads(1)
    result_root = cfg["output"]
    dataset_root = result_root/"dataset"
    manifest = json.loads((dataset_root/"manifest.json").read_text())
    if manifest["sam_signature"] != load_deployment(cfg)["signature"] or manifest["frames"] != cfg["frame_count"]:
        raise ValueError("Visualization requires the completed authorized dataset")
    total = manifest["frames"]
    directory = result_root/"visualizations"/half_slug(cfg)
    if start is not None:
        if not 0 <= start < start+count <= total:
            raise ValueError("The requested source frame range is outside the broadcast half")
        render(cfg, dataset_root, manifest, start, start+count, directory/"a_la_demande")
        return
    clips = [render(cfg, dataset_root, manifest, begin, begin+75, directory)
             for begin in (total//5, total//2, (total*4)//5)]
    write_json(directory/"clips.json", {"clips": clips})
    lines = ["# Meshes MHR projetés dans la vidéo", "",
             "Trois extraits à 25 Hz répartis sur la mi-temps. Le maillage filaire est superposé à l’image broadcast.",
             "", "| Images source | Vidéo | Aperçu |", "| --- | --- | --- |"]
    for clip in clips:
        lines.append(f"| {clip['start_frame']}–{clip['stop_frame_exclusive']-1} | "
                     f"[MP4]({clip['video']}) | [PNG]({clip['image']}) |")
    write_atomic(directory/"README.md", lambda p: p.write_text("\n".join(lines)+"\n", encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--frames", type=int, default=75)
    args = parser.parse_args()
    run(load_campaign(args.config), args.start_frame, args.frames)
