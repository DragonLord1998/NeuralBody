"""Another body from the same character: taller or smaller, heavier or lighter. For tests, for training and to try things out."""

import copy
import numpy as np


def vary(c, tall=1.0, wide=1.0):
    """every bone `tall` times as long; the flesh around it `wide` times as thick, less at head, hands and feet"""
    out = copy.copy(c)
    out._shape = None
    r = c.roles
    stiff = np.zeros(len(c.parent), bool)  # head, hands, feet and what hangs on them only grow
    for k in ("head", "hand_l", "hand_r", "foot_l", "foot_r"):
        stiff[r[k]] = True
    along = np.zeros((len(c.parent), 3))
    for j, p in enumerate(c.parent):
        stiff[j] |= p >= 0 and stiff[p]
    owner = np.full(len(c.parent), -1)
    for s in "lr":
        for k in ("collar", "upper_arm", "forearm"):
            if f"{k}_{s}" in r:
                owner[r[f"{k}_{s}"]], along[r[f"{k}_{s}"]] = r[f"{k}_{s}"], [1, 0, 0]
        for k in ("thigh", "shin"):
            owner[r[f"{k}_{s}"]], along[r[f"{k}_{s}"]] = r[f"{k}_{s}"], [0, 1, 0]
    for k in ("hips", "spine", "chest", "neck"):
        along[r[k]] = [0, 1, 0]
    for j, p in enumerate(c.parent):
        if not along[j].any() and p >= 0:
            along[j] = along[p]
        if not along[j].any():
            along[j] = [0, 1, 0]
    # in the common pose every bone lies along an axis of the room: thicker means wider across it
    x, new = c.points, np.zeros_like(c.points)
    trunk_mid = c.joints * tall
    for k in range(c.bones.shape[1]):
        b, w = c.bones[:, k], c.weights[:, k, None]
        d = x - c.joints[b]
        grow = np.where(stiff[b][:, None], tall, along[b] * tall + (1 - along[b]) * tall * (1 + (wide / tall - 1) * (0.8 if wide > tall else 1.0)))
        new += w * (trunk_mid[b] + d * grow)
    joints = c.joints * tall
    down = new[:, 1].min()
    new[:, 1] -= down
    joints[:, 1] -= down
    out.points, out.joints = new, joints
    # back into the pose of the file: every bone keeps its own turn
    out.file_joints = c.file_joints.copy()
    for j, p in enumerate(c.parent):
        out.file_joints[j] = joints[j] if p < 0 else out.file_joints[p] + c.made[p].T @ (joints[j] - joints[p])
    M = np.zeros((len(x), 3, 3))
    move = np.zeros_like(new)
    for k in range(c.bones.shape[1]):
        b, w = c.bones[:, k], c.weights[:, k]
        M += w[:, None, None] * c.made[b]
        move += w[:, None] * (joints[b] - np.einsum("nab,nb->na", c.made[b], out.file_joints[b]))
    out.file_points = np.linalg.solve(M, (new - move)[..., None])[..., 0]
    out.height, out.tall = float(new[:, 1].max()), float(joints[r["hips"], 1])
    return out
