"""Reconstruct and place exported MHR meshes with the matching TorchScript asset."""

import hashlib

import numpy as np
import torch

FIELDS = ("shape_params", "mhr_model_params", "expr_params")
VERTICES = 18439
FACES = 36874
TOLERANCE_M = 2e-5


class Reconstructor:
    def __init__(self, path, device="cpu"):
        self.device = torch.device(device)
        self.model = torch.jit.load(str(path), map_location=self.device).eval()

    @torch.inference_mode()
    def __call__(self, params):
        vertices, _ = self.model(*(torch.as_tensor(params[key], device=self.device) for key in FIELDS))
        # Match the units and axes of the SAM 3D Body head.
        vertices = vertices / 100
        vertices[..., [1, 2]] *= -1
        return vertices.cpu().numpy()


def camera_record(row):
    return np.asarray(row.K).reshape(3, 3), np.asarray(row.R).reshape(3, 3), np.asarray(row.t)


class Meshes:
    def __init__(self, dataset, asset, *, device="cpu"):
        from .reader import check_file

        if dataset.meshes is None:
            raise FileNotFoundError("Open this partition with its Mesh parameters download before reconstructing meshes")
        self.dataset = dataset
        check_file(asset, dataset.manifest["mhr_asset_sha256"])
        self.faces = np.load(dataset.mesh_directory / "faces.npy", allow_pickle=False)
        actual = hashlib.sha256(self.faces.astype("<i8").tobytes()).hexdigest()
        if actual != dataset.manifest["mhr_topology_sha256"]:
            raise ValueError("MHR faces do not match the dataset")
        self.engine = Reconstructor(asset, device=device)

    def relative(self, rows, batch_size=12):
        if not len(rows):
            return np.empty((0, int(self.faces.max())+1, 3), dtype=np.float32)
        if not self.dataset.quality.mesh_valid.to_numpy()[rows].all():
            raise ValueError("Request includes observations without valid MHR parameters")
        return np.concatenate([
            self.engine(self.dataset.mesh_parameters(rows[lo:lo+batch_size]))
            for lo in range(0, len(rows), batch_size)
        ])

    def place_frame(self, frame, rows, vertices, stage):
        if not (self.dataset.observations.file_name.to_numpy()[rows] == frame).all():
            raise ValueError("Mesh placement requires a single matching camera frame")
        K, R, t = camera_record(self.dataset.cameras.loc[frame])
        poses = self.dataset.poses
        if stage == "sam_native":
            camera = vertices + poses["pred_cam_t"].oindex[rows][:, None, :]
        else:
            offset = poses["sam_origin_to_hips_camera"].oindex[rows]
            root = poses[f"root_{stage}_camera"].oindex[rows]
            camera = vertices - offset[:, None, :] + root[:, None, :]
        world = (camera - t) @ R
        return camera, world, K
