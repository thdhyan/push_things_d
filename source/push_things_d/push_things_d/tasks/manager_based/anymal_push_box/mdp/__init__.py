# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""This sub-module contains the functions that are specific to the environment."""

import math

import torch

from isaaclab.envs.mdp import *  # noqa: F401, F403

from .rewards import *  # noqa: F401, F403


def get_robot_joint_names() -> list[str]:
    """Return joint names for the AnyMal robot if available.

    If the upstream asset config exposes `joint_names` we return it,
    otherwise an empty list is returned (the manager code may interpret
    that as 'all joints').
    """
    try:
        from isaaclab_assets.robots.anymal import ANYMAL_C_CFG  # type: ignore
    except Exception:
        ANYMAL_C_CFG = None

    default_names = [".*HAA", ".*HFE", ".*KFE"]
    if ANYMAL_C_CFG is None:
        return default_names
    names = getattr(ANYMAL_C_CFG, "joint_names", []) or []
    # If joint_names exists but is empty, provide a sensible default regex list
    if len(names) == 0:
        return default_names
    return names


def _get_articulation(env, name: str):
    return env.scene[name]


def joint_positions(env) -> torch.Tensor:
    """Return joint positions for the robot (per-env).

    Shape: [num_envs, n_joints]
    """
    robot = _get_articulation(env, "robot")
    jp = getattr(robot.data, "joint_pos", None)
    if jp is None:
        # fallback: zeros
        n = robot.num_joints if hasattr(robot, "num_joints") else 0
        return torch.zeros((env.num_envs, n), device=env.device)
    return jp


def joint_velocities(env) -> torch.Tensor:
    robot = _get_articulation(env, "robot")
    jv = getattr(robot.data, "joint_vel", None)
    if jv is None:
        n = robot.num_joints if hasattr(robot, "num_joints") else 0
        return torch.zeros((env.num_envs, n), device=env.device)
    return jv


def joint_torques(env) -> torch.Tensor:
    robot = _get_articulation(env, "robot")
    jt = None
    for attr in ("joint_effort", "joint_torque", "joint_forces"):
        jt = getattr(robot.data, attr, None)
        if jt is not None:
            break
    if jt is None:
        n = robot.num_joints if hasattr(robot, "num_joints") else 0
        return torch.zeros((env.num_envs, n), device=env.device)
    return jt


def _read_root_pos(asset, env=None):
    # helper to read a root position (num_envs, 3)
    # Some scene entities (XFormPrim) may not expose a `.data` attribute. Check first.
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

    # prefer world-space variant for articulations / rigid objects
    rp = getattr(asset.data, "root_pos_w", None) if hasattr(asset, "data") else None
    if rp is None and hasattr(asset, "data"):
        rp = getattr(asset.data, "root_pos", None)
    if rp is None:
        # some assets use `pos`
        rp = getattr(asset.data, "pos", None)
    if rp is None:
        # fallback: create zeros sized to env.num_envs (if available) and on proper device
        if env is not None:
            n = int(env.num_envs)
            device = env.device
            return torch.zeros((n, 3), device=device)
        # last resort: try asset._ALL_INDICES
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


def box_pose(env) -> torch.Tensor:
    """Return box position and orientation concatenated: [pos(3), quat(4)].

    Result shape: [num_envs, 7]
    """
    # prefer physics-backed rigid objects (have `.data`) to transforms
    box = env.scene.rigid_objects["box"] if "box" in getattr(env.scene, "rigid_objects", {}) else env.scene["box"]
    pos = _read_root_pos(box, env)
    rot = getattr(box.data, "root_rot", None)
    if rot is None:
        rot = getattr(box.data, "rot", None)
    if rot is None:
        # fallback quaternion
        rot = torch.zeros((pos.shape[0], 4), device=pos.device)
        rot[:, 0] = 1.0
    return torch.cat((pos, rot), dim=1)


def goal_pose(env) -> torch.Tensor:
    # prefer using the command term's goal_w, else use rigid_objects or plain asset
    term = None
    try:
        term = env.command_manager.get_term("goal_region")
    except Exception:
        term = None
    if term is not None and hasattr(term, "goal_w"):
        pos = term.goal_w[:, :3]
        rot = torch.zeros((pos.shape[0], 4), device=pos.device)
        rot[:, 0] = 1.0
    else:
        goal = env.scene.rigid_objects.get("goal", None) if hasattr(env.scene, "rigid_objects") else None
        if goal is None:
            try:
                goal = env.scene["goal"]
            except Exception:
                goal = None
        pos = _read_root_pos(goal, env) if goal is not None else torch.zeros((int(env.num_envs), 3), device=env.device)
        rot = getattr(goal.data, "root_rot", None) if hasattr(goal, "data") else None
        if rot is None and hasattr(goal, "data"):
            rot = getattr(goal.data, "rot", None)
    if rot is None:
        rot = torch.zeros((pos.shape[0], 4), device=pos.device)
        rot[:, 0] = 1.0
    return torch.cat((pos, rot), dim=1)


def reset_robot_state(env, **kwargs) -> None:
    """Reset robot joints and root state to defaults for given env ids.

    Manager will call this with the appropriate env id mask; we simply write
    default states back into simulation for the requested indices.
    """
    # asset_cfg provided by manager; asset is available via scene
    asset_cfg = kwargs.get("asset_cfg")
    robot = env.scene[asset_cfg.name]
    if hasattr(robot.data, "default_joint_pos"):
        joint_pos = robot.data.default_joint_pos
        joint_vel = robot.data.default_joint_vel
        robot.write_joint_state_to_sim(joint_pos, joint_vel, None, None)
    if hasattr(robot.data, "default_root_state"):
        default_root_state = robot.data.default_root_state
        robot.write_root_pose_to_sim(default_root_state[:, :7], None,)
        robot.write_root_velocity_to_sim(default_root_state[:, 7:], None,)


def reset_box_and_goal(env, **kwargs) -> None:
    """Randomize box and goal positions within a radius around the robot.

    This writes new root poses for the box and goal primitives.
    """
    robot = env.scene["robot"]
    box_cfg = kwargs.get("box_cfg")
    goal_cfg = kwargs.get("goal_cfg")
    box_spawn_radius = kwargs.get("box_spawn_radius", 0.25)
    box_half_z = kwargs.get("box_half_z", 0.125)
    box = env.scene.rigid_objects.get(box_cfg.name, None) if hasattr(env.scene, "rigid_objects") else None
    if box is None and box_cfg.name in env.scene:
        box = env.scene[box_cfg.name]
    goal = env.scene.rigid_objects.get(goal_cfg.name, None) if hasattr(env.scene, "rigid_objects") else None
    if goal is None and goal_cfg.name in env.scene:
        goal = env.scene[goal_cfg.name]

    # center positions at environment origin
    origins = env.scene.env_origins
    num = origins.shape[0]

    # get curriculum params
    box_distance = env.cfg.box_distance
    box_mass = env.cfg.box_mass
    box_spawn_radius = env.cfg.box_spawn_radius

    # set box position randomly within box_spawn_radius
    box_radii = torch.rand((num,), device=origins.device) * box_spawn_radius
    box_angles = torch.rand((num,), device=origins.device) * 2 * math.pi
    box_offsets = torch.stack((torch.cos(box_angles), torch.sin(box_angles), torch.zeros_like(box_angles)), dim=1)
    box_positions = origins[:, :3] + box_offsets * box_radii
    box_positions[:, 2] += box_half_z

    # set goal position randomly around the robot at distance box_distance
    goal_angles = torch.rand((num,), device=origins.device) * 2 * math.pi
    goal_offsets = torch.stack((torch.cos(goal_angles), torch.sin(goal_angles), torch.zeros_like(goal_angles)), dim=1)
    goal_positions = origins[:, :3] + goal_offsets * box_distance
    goal_positions[:, 2] += 0.06  # lift slightly above ground

    # default rotations (identity quaternion)
    box_quat = torch.zeros((num, 4), device=origins.device)
    box_quat[:, 0] = 1.0
    goal_quat = torch.zeros((num, 4), device=origins.device)
    goal_quat[:, 0] = 1.0

    # write to sim (fallback to attribute names usually provided by Articulation)
    try:
        box.write_root_pose_to_sim(box_positions, box_quat, None)
    except Exception:
        # some asset types expose a different API; try a permissive write
        try:
            box.write_root_pose_to_sim(box_positions, None)
        except Exception:
            pass

    # set box mass
    try:
        masses = torch.full((num,), box_mass, device=origins.device)
        box.root_physx_view.set_masses(masses)
    except Exception:
        pass

    # goal might be a visual XFormPrim or managed by a goal term; set via command term first
    try:
        term = env.command_manager.get_term("goal_region")
    except Exception:
        term = None
    if term is not None and hasattr(term, "set_goal_world"):
        try:
            term.set_goal_world(None, goal_positions[:, 0], goal_positions[:, 1], None)
        except Exception:
            pass
    # update visual asset if possible
    try:
        goal.write_root_pose_to_sim(goal_positions, goal_quat, None)
    except Exception:
        try:
            goal.write_root_pose_to_sim(goal_positions, None)
        except Exception:
            pass


def time_out(env) -> torch.Tensor:
    # same logic used elsewhere in the repo
    return env.episode_length_buf >= env.max_episode_length - 1