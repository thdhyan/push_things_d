# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as loco_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_c.flat_env_cfg import AnymalCFlatEnvCfg

from . import mdp

import push_things.tasks.box_pushing.mdp as box_mdp

# import isaaclab.managers.mdp as mdp

LOW_LEVEL_ENV_CFG = AnymalCFlatEnvCfg()


def linear_curriculum(env, env_ids, old_value, initial_value, final_value, num_steps):
    curriculum_step = env.common_step_counter
    value = initial_value + (final_value - initial_value) * min(curriculum_step / num_steps, 1.0)
    return value


class CurriculumCfg:
    def __init__(self):
        self.box_mass = CurrTerm(func=mdp.modify_env_param, params={"address": "cfg.box_mass", "modify_fn": linear_curriculum, "modify_params": {"initial_value": 8.0, "final_value": 20.0, "num_steps": 100000}})
        self.box_distance = CurrTerm(func=mdp.modify_env_param, params={"address": "cfg.box_distance", "modify_fn": linear_curriculum, "modify_params": {"initial_value": 0.5, "final_value": 2.0, "num_steps": 100000}})
        self.box_spawn_radius = CurrTerm(func=mdp.modify_env_param, params={"address": "cfg.box_spawn_radius", "modify_fn": linear_curriculum, "modify_params": {"initial_value": 0.25, "final_value": 1.0, "num_steps": 100000}})


@configclass
class ActionsCfg:
    pre_trained_policy_action: box_mdp.PreTrainedPolicyActionCfg = box_mdp.PreTrainedPolicyActionCfg(
        asset_name="robot",
        policy_path=f"{ISAACLAB_NUCLEUS_DIR}/Policies/ANYmal-C/Blind/policy.pt",
        low_level_decimation=4,
        low_level_actions=LOW_LEVEL_ENV_CFG.actions.joint_pos,
        low_level_observations=LOW_LEVEL_ENV_CFG.observations.policy,
    )

@configclass
class AnyMalPushBoxEnvCfg(AnymalCFlatEnvCfg):
    # Override actions
    actions: ActionsCfg = ActionsCfg()

    # Override scene to add box and goal
    def __post_init__(self):
        super().__post_init__()
        
        # Add box
        self.scene.box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/box",
            spawn=sim_utils.CuboidCfg(
                size=(0.5, 0.5, 0.5),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=False,
                    disable_gravity=False,
                    solver_position_iteration_count=12,
                    solver_velocity_iteration_count=2,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=8.0),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    contact_offset=0.015,
                    rest_offset=0.008,
                    torsional_patch_radius=0.025,
                    min_torsional_patch_radius=0.015,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.8, 0.2)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.25),
            ),
        )
        
        # Add goal
        self.scene.goal = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/goal",
            spawn=sim_utils.SphereCfg(
                radius=0.06,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            ),
        )

        # Add curriculum attributes
        self.box_distance = 0.5
        self.box_mass = 8.0
        self.box_spawn_radius = 0.25

        # Adjust observations
        # We need to add box and goal observations
        # Assuming policy group exists in base config
        if hasattr(self.observations, "policy"):
            self.observations.policy.box_pos = ObsTerm(func=mdp.object_position_in_robot_root_frame, params={"object_name": "box"})
            self.observations.policy.goal_pos = ObsTerm(func=mdp.object_position_in_robot_root_frame, params={"object_name": "goal"})
        
        # Adjust rewards
        self.rewards.box_dist_to_goal = RewTerm(
            func=mdp.object_distance_to_goal,
            params={"object_name": "box", "goal_name": "goal"},
            weight=-1.0,
        )
        
        # Adjust terminations
        self.terminations.box_out_of_bounds = DoneTerm(
            func=mdp.root_height_below_minimum,
            params={"minimum_height": -0.5, "asset_cfg": SceneEntityCfg("box")},
        )
        
        # Curriculum manager
        self.curriculum = CurriculumCfg()
