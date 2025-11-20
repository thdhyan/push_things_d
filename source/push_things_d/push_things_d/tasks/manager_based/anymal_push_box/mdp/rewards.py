# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch

from isaaclab.assets import Articulation


def _read_root_pos(asset, env=None) -> torch.Tensor:
    # helper to read a root position (num_envs, 3)
    if not hasattr(asset, "data"):
        if env is not None:
            return torch.zeros((int(env.num_envs), 3), device=env.device)
        num = getattr(asset, "_ALL_INDICES", 0)
        try:
            if isinstance(num, torch.Tensor):
                n = int(num.numel()) if num.dim() > 0 else int(num.item())
            else:
                n = int(num)
        except Exception:
            n = 0
        return torch.zeros((n, 3))

    # prefer world-space attributes for physics-backed rigid objects
    rp = getattr(asset.data, "root_pos_w", None) if hasattr(asset, "data") else None
    if rp is None and hasattr(asset, "data"):
        rp = getattr(asset.data, "root_pos", None)
    if rp is None:
        # some assets use `pos`
        rp = getattr(asset.data, "pos", None)
    if rp is None:
        # fallback: use env.num_envs/device when available
        if env is not None:
            n = int(env.num_envs)
            device = env.device
            return torch.zeros((n, 3), device=device)
        num = getattr(asset, "_ALL_INDICES", 0)
        try:
            if isinstance(num, torch.Tensor):
                n = int(num.numel()) if num.dim() > 0 else int(num.item())
            else:
                n = int(num)
        except Exception:
            n = 0
        return torch.zeros((n, 3))
    return rp


def alive_reward(env) -> torch.Tensor:
    # simple running reward (1 per step unless terminated)
    reset_terminated = getattr(env, "reset_terminated", None)
    if reset_terminated is None:
        return torch.ones((env.num_envs,), device=env.device)
    return 1.0 - reset_terminated.float()


def box_to_goal_distance(env) -> torch.Tensor:
    box = env.scene.rigid_objects["box"] if "box" in getattr(env.scene, "rigid_objects", {}) else env.scene["box"]
    term = None
    try:
        term = env.command_manager.get_term("goal_region")
    except Exception:
        term = None
    if term is not None and hasattr(term, "goal_w"):
        gp = term.goal_w[:, :2]
    else:
        goal = env.scene.rigid_objects.get("goal", None) if hasattr(env.scene, "rigid_objects") else None
        if goal is None:
            try:
                goal = env.scene["goal"]
            except Exception:
                goal = None
        gp = _read_root_pos(goal, env)[:, :2]
    bp = _read_root_pos(box, env)[:, :2]
    diff = bp - gp
    dist = torch.norm(diff, dim=1)
    return dist.unsqueeze(dim=1)


def box_velocity_penalty(env) -> torch.Tensor:
    box = env.scene.rigid_objects["box"] if "box" in getattr(env.scene, "rigid_objects", {}) else env.scene["box"]
    vel = getattr(box.data, "root_lin_vel_w", None) if hasattr(box, "data") else None
    if vel is None and hasattr(box, "data"):
        vel = getattr(box.data, "root_lin_vel", None)
    if vel is None:
        vel = getattr(box.data, "lin_vel", None)
    if vel is None:
        return torch.zeros((env.num_envs, 1), device=env.device)
    speed = torch.norm(vel, dim=1)
    return speed.unsqueeze(dim=1)


def box_reached_goal(env, threshold: float = 0.12) -> torch.Tensor:
    # returns 1.0 when reached, else 0.0
    box = env.scene.rigid_objects["box"] if "box" in getattr(env.scene, "rigid_objects", {}) else env.scene["box"]
    bp = _read_root_pos(box, env)
    term = None
    try:
        term = env.command_manager.get_term("goal_region")
    except Exception:
        term = None
    if term is not None and hasattr(term, "goal_w"):
        gp = term.goal_w[:, :3]
    else:
        goal = env.scene.rigid_objects.get("goal", None) if hasattr(env.scene, "rigid_objects") else None
        if goal is None:
            try:
                goal = env.scene["goal"]
            except Exception:
                goal = None
        gp = _read_root_pos(goal, env)
    dist = torch.norm(bp - gp, dim=1)
    reached = (dist <= threshold).to(torch.float32)
    return reached.unsqueeze(dim=1)


def object_position_in_robot_root_frame(env, object_name: str) -> torch.Tensor:
    """Compute the position of an object relative to the robot's root frame.

    Args:
        env: The environment.
        object_name: Name of the object in the scene.

    Returns:
        Position of the object in the robot's root frame (num_envs, 3).
    """
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils import math as math_utils

    object_pos = _read_root_pos(env.scene[object_name], env)
    robot_pos = _read_root_pos(env.scene["robot"], env)
    robot_quat = env.scene["robot"].data.root_quat_w

    # Relative position in world frame
    rel_pos_world = object_pos - robot_pos

    # Transform to robot's local frame
    rel_pos_local = math_utils.quat_rotate_inverse(robot_quat, rel_pos_world)

    return rel_pos_local


def object_distance_to_goal(env, object_name: str, goal_name: str) -> torch.Tensor:
    """Compute the distance between an object and the goal.

    Args:
        env: The environment.
        object_name: Name of the object in the scene.
        goal_name: Name of the goal in the scene.

    Returns:
        Distance between the object and the goal (num_envs,).
    """
    object_pos = _read_root_pos(env.scene[object_name], env)
    goal_pos = _read_root_pos(env.scene[goal_name], env)
    dist = torch.norm(object_pos - goal_pos, dim=1)
    return dist


def root_height_below_minimum(env, minimum_height: float, asset_cfg) -> torch.Tensor:
    """Check if the root height of an asset is below a minimum height.

    Args:
        env: The environment.
        minimum_height: The minimum height threshold.
        asset_cfg: Configuration for the asset.

    Returns:
        Boolean tensor indicating if height is below minimum (num_envs,).
    """
    pos = _read_root_pos(env.scene[asset_cfg.name], env)
    height = pos[:, 2]
    below = (height < minimum_height)
    return below