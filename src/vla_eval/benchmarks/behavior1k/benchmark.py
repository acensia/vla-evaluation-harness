"""BEHAVIOR-1K benchmark implementation.

BEHAVIOR-1K is a long-horizon household-activity benchmark built on OmniGibson (NVIDIA Isaac Sim).
The 2025 BEHAVIOR Challenge defines a 50-task evaluation suite (B10/B20/B30/B40/B50) using the
R1Pro mobile-manipulation robot.

References:
    - https://behavior.stanford.edu
    - https://github.com/StanfordVL/BEHAVIOR-1K
    - OmniGibson/omnigibson/learning/eval.py (official Evaluator, ≤ v3.7.x)
    - OmniGibson/omnigibson/eval/evaluator.py (official Evaluator, v3.9+)

Key facts:
    - Robot: R1Pro (23-D absolute joint-position action space).
    - Action layout (matching ``ACTION_QPOS_INDICES["R1Pro"]``):
        base[0:3], torso[3:7], left_arm[7:14], left_gripper[14:15],
        right_arm[15:22], right_gripper[22:23].
    - Cameras: head 720x720, left_wrist 480x480, right_wrist 480x480.
    - Success: ``info["done"]["success"]`` (binary); the challenge separately reports a partial
      Q-score, but we only surface the binary flag here — partial scoring lives in the official
      ``score_utils.compute_final_q_score``.
    - Max steps default: 5000 (or 2× human demo length when known).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from anyio.to_thread import run_sync as _run_in_thread

from vla_eval.benchmarks.base import StepBenchmark, StepResult
from vla_eval.dirs import ensure_license
from vla_eval.recording import EpisodeRecorder, NullEpisodeRecorder
from vla_eval.specs import IMAGE_RGB, LANGUAGE, RAW, DimSpec
from vla_eval.types import Action, EpisodeResult, Observation, Task

logger = logging.getLogger(__name__)

# 50-task BEHAVIOR Challenge 2025 evaluation suite.
# Mirrors omnigibson.learning.utils.eval_utils.TASK_NAMES_TO_INDICES.
B50_TASKS: list[str] = [
    # B10
    "turning_on_radio",
    "picking_up_trash",
    "putting_away_Halloween_decorations",
    "cleaning_up_plates_and_food",
    "can_meat",
    "setting_mousetraps",
    "hiding_Easter_eggs",
    "picking_up_toys",
    "rearranging_kitchen_furniture",
    "putting_up_Christmas_decorations_inside",
    # B20
    "set_up_a_coffee_station_in_your_kitchen",
    "putting_dishes_away_after_cleaning",
    "preparing_lunch_box",
    "loading_the_car",
    "carrying_in_groceries",
    "bringing_in_wood",
    "moving_boxes_to_storage",
    "bringing_water",
    "tidying_bedroom",
    "outfit_a_basic_toolbox",
    # B30
    "sorting_vegetables",
    "collecting_childrens_toys",
    "putting_shoes_on_rack",
    "boxing_books_up_for_storage",
    "storing_food",
    "clearing_food_from_table_into_fridge",
    "assembling_gift_baskets",
    "sorting_household_items",
    "getting_organized_for_work",
    "clean_up_your_desk",
    # B40
    "setting_the_fire",
    "clean_boxing_gloves",
    "wash_a_baseball_cap",
    "wash_dog_toys",
    "hanging_pictures",
    "attach_a_camera_to_a_tripod",
    "clean_a_patio",
    "clean_a_trumpet",
    "spraying_for_bugs",
    "spraying_fruit_trees",
    # B50
    "make_microwave_popcorn",
    "cook_cabbage",
    "chop_an_onion",
    "slicing_vegetables",
    "chopping_wood",
    "cook_hot_dogs",
    "cook_bacon",
    "freeze_pies",
    "canning_food",
    "make_pizza",
]

# 23-D R1Pro action: matches ACTION_QPOS_INDICES["R1Pro"].
R1PRO_ACTION_DIM = 23

# Sensor key suffixes in OmniGibson's flattened observation dict.
# After ``flatten_obs_dict``, RGB lives at ``{camera_name}{RGB_SUFFIX}``
# and the R1Pro proprioceptive vector at ``PROPRIO_KEY``.
RGB_SUFFIX = "::rgb"
PROPRIO_KEY = "robot_r1::proprio"

# Default camera names from ROBOT_CAMERA_NAMES["R1Pro"].
R1PRO_CAMERAS: dict[str, str] = {
    "head": "robot_r1::robot_r1:zed_link:Camera:0",
    "left_wrist": "robot_r1::robot_r1:left_realsense_link:Camera:0",
    "right_wrist": "robot_r1::robot_r1:right_realsense_link:Camera:0",
}


def _humanize(task_name: str) -> str:
    """``"turning_on_radio"`` → ``"turning on radio"``."""
    return task_name.replace("_", " ")


def _import_eval_utils() -> Any:
    """Import the official eval helpers across BEHAVIOR-1K versions.

    v3.9 moved ``omnigibson.learning.utils.eval_utils`` to ``omnigibson.eval.utils.eval_utils``.
    The symbols we use (``generate_basic_environment_config``, ``flatten_obs_dict``,
    ``PROPRIOCEPTION_INDICES``) kept their signatures across the move.
    """
    try:
        from omnigibson.eval.utils import eval_utils  # v3.9+
    except ImportError:
        from omnigibson.learning.utils import eval_utils  # ≤ v3.7.x
    return eval_utils


def _import_og_teleop() -> tuple[Any, Any]:
    """Import gello's teleop helpers across BEHAVIOR-1K versions.

    v3.9 moved ``gello.robots.sim_robot.og_teleop_{cfg,utils}`` to ``gello.utils.og_teleop_{cfg,utils}``.
    Returns ``(og_teleop_cfg, og_teleop_utils)``.
    """
    try:
        from gello.utils import og_teleop_cfg, og_teleop_utils  # v3.9+
    except ImportError:
        from gello.robots.sim_robot import og_teleop_cfg, og_teleop_utils  # ≤ v3.7.x
    return og_teleop_cfg, og_teleop_utils


class Behavior1KBenchmark(StepBenchmark):
    """BEHAVIOR-1K (OmniGibson) household-activity benchmark.

    Non-obvious behaviors:
        - **Heavy lazy imports**: ``omnigibson`` and Isaac Sim are imported inside ``_init_og()``
          rather than at module top.  Importing OmniGibson boots the Isaac Sim runtime and consumes
          several gigabytes of VRAM, so we delay until ``get_tasks()`` / ``reset()`` actually need
          it.  Also keeps ``vla-eval test --validate`` (a pure import-string check) fast.
        - **Action format**: ``env.step()`` expects a ``torch.Tensor``, not numpy.  Converted in
          ``step()``.
        - **Observation flattening**: OmniGibson's nested observation
          (``obs["robot_r1"]["sensors"]["zed"]["rgb"]``) is flattened with a ``::`` delimiter via
          the official ``flatten_obs_dict`` helper.  We then look up cameras by their canonical
          sensor key.
        - **Task description**: BehaviorTask does not expose a natural language instruction; we use
          the snake-case task name with underscores replaced by spaces, matching common VLA practice.
        - **Single robot supported**: R1Pro only (the BEHAVIOR Challenge 2025 standard track).  A1
          is reachable through OmniGibson but not exercised here.

    Args:
        tasks: Subset of B50 task names to evaluate.  ``None`` runs all 50.
        partial_scene_load: Pass through to OmniGibson — load only rooms relevant to the task to
            speed up scene construction.
        max_steps: Per-episode step cap.  ``None`` keeps OmniGibson's default (5000 in
            ``generate_basic_environment_config``).
        send_proprio: Include the R1Pro proprio vector (``robot_r1::proprio``, 256-D) in observations.
        send_base_yaw: Append ``[sin(base_yaw), cos(base_yaw)]`` to ``states`` (61-D → 63-D) so the
            pi behavior server can restore the 2025 odom-frame ``base_qvel`` convention (see
            docs/pi-behavior/issues/base-qvel-frame-mismatch.md). Off by default: a 61-D state is
            passed through by that server unchanged, and other servers expect exactly 61-D.
        camera_names: Which cameras to forward to the model server.  Defaults to all three
            (``head``, ``left_wrist``, ``right_wrist``).
        env_wrapper_target: Hydra ``_target_`` for the env wrapper.  By default we use OmniGibson's
            ``EnvironmentWrapper`` no-op wrapper; override to plug in challenge-specific behaviour.
        task_instance_id: Per-instance TRO state(s) to load after ``env.reset()``, mirroring the
            official ``Evaluator.load_task_instance``.  Without this the env starts from
            BehaviorTask's default instance (idx 0); with it set, the cached
            ``<scene>_task_<activity>_instances/<...>-tro_state.json`` is applied so the initial
            object placement matches the recorded demos.  Required for demo-replay reproductions.

            Accepts:
                - ``None`` — use BehaviorTask's default instance every episode (no TRO state load).
                - ``int`` — fix the same instance for every episode.
                - ``list[int]`` — sweep instances; episode ``i`` uses ``ids[i % len(ids)]``.  Use
                  this to reproduce the challenge protocol (50 tasks × 10 instances).
        task_instance_mode: Instance split to load from — ``train``, ``public_test`` (default) or
            ``hidden_test``.  Only consulted on BEHAVIOR-1K v3.9+ (the 2026-challenge dataset splits
            instances by mode); ≤ v3.7.x has a single instance directory and ignores this.
    """

    _ALL_RECORD_FIELDS = frozenset(
        {"reward", "done", "terminated", "truncated", "success", "action", "proprio", "wall_time", "task_instance_id"}
    )

    def __init__(
        self,
        tasks: list[str] | None = None,
        partial_scene_load: bool = True,
        max_steps: int | None = None,
        send_proprio: bool = False,
        send_base_yaw: bool = False,
        camera_names: list[str] | None = None,
        env_wrapper_target: str = "omnigibson.envs.env_wrapper.EnvironmentWrapper",
        task_instance_id: int | list[int] | None = None,
        task_instance_mode: str = "public_test",
        grasp_window: float | None = None,
        demo_parity_sensors: bool = True,
    ) -> None:
        super().__init__()
        if tasks is not None:
            unknown = [t for t in tasks if t not in B50_TASKS]
            if unknown:
                raise ValueError(f"Unknown BEHAVIOR-1K tasks: {unknown}")
        self._task_names: list[str] = list(tasks) if tasks else list(B50_TASKS)
        self._partial_scene_load = partial_scene_load
        self._max_steps = max_steps
        self._send_proprio = send_proprio
        self._send_base_yaw = send_base_yaw
        self._camera_names = camera_names or list(R1PRO_CAMERAS.keys())
        unknown_cams = [c for c in self._camera_names if c not in R1PRO_CAMERAS]
        if unknown_cams:
            raise ValueError(f"Unknown R1Pro cameras: {unknown_cams}. Valid: {list(R1PRO_CAMERAS)}")
        self._env_wrapper_target = env_wrapper_target
        # Normalize int|list|None to list[int]|None so reset() can index by ``episode_idx`` uniformly.
        if task_instance_id is None:
            self._task_instance_ids: list[int] | None = None
        elif isinstance(task_instance_id, int):
            self._task_instance_ids = [task_instance_id]
        else:
            if not task_instance_id:
                raise ValueError("task_instance_id list must not be empty")
            self._task_instance_ids = [int(i) for i in task_instance_id]

        self._task_instance_mode = task_instance_mode
        # None = keep the stack's default (0.3 on v3.9 — what the 2026 demos were
        # collected under). The old hard-coded 0.75 made assisted grasping 2.5x
        # harder than the demo-collection environment.
        self._grasp_window = grasp_window
        self._demo_parity_sensors = demo_parity_sensors

        self._env: Any = None
        self._current_task_name: str | None = None
        self._available_tasks: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Lazy initialization
    # ------------------------------------------------------------------

    def _init_og(self) -> None:
        """First-time import + side-effect setup for OmniGibson."""
        if self._available_tasks is not None:
            return
        from omnigibson.macros import gm, macros

        _, og_teleop_utils = _import_og_teleop()

        # Match the official challenge eval defaults from learning/eval.py.
        # ``HEADLESS=True`` is critical: without it Isaac Sim tries to start
        # the XR viewport extension and segfaults on a headless GPU node.
        gm.HEADLESS = True
        gm.USE_GPU_DYNAMICS = False
        gm.ENABLE_TRANSITION_RULES = True
        if self._grasp_window is not None:
            with macros.unlocked():
                macros.robots.manipulation_robot.GRASP_WINDOW = self._grasp_window

        self._ensure_assets(Path(gm.DATA_PATH))
        self._available_tasks = og_teleop_utils.load_available_tasks()
        missing = [t for t in self._task_names if t not in self._available_tasks]
        if missing:
            raise RuntimeError(
                f"BEHAVIOR-1K tasks not available in installed dataset: {missing}. "
                "Check that the challenge task-instance data (2025-challenge-task-instances for "
                "BEHAVIOR-1K ≤ v3.7.x, 2026-challenge-task-instances for v3.9+) is mounted at gm.DATA_PATH."
            )

    def _ensure_assets(self, data_path: Path) -> None:
        """Make sure BEHAVIOR-1K scene + task data is available at ``data_path``.

        First call on a fresh host prompts for licence acceptance and runs OmniGibson's three
        ``download_*`` helpers.  Idempotent: a populated directory short-circuits via the marker check.
        """
        # v3.9+ trees ship the 2026 challenge instances; ≤ v3.7.x the 2025 ones.
        markers = ("2026-challenge-task-instances", "2025-challenge-task-instances")
        if any((data_path / m).exists() for m in markers):
            return
        ensure_license(
            "behavior-dataset-tos",
            url="https://behavior.stanford.edu/dataset",
            description="BEHAVIOR Dataset ToS (one-time, ~35 GiB download).",
        )
        data_path.mkdir(parents=True, exist_ok=True)
        from omnigibson.utils import asset_utils

        download_instances = getattr(asset_utils, "download_2026_challenge_task_instances", None)
        if download_instances is None:
            download_instances = asset_utils.download_2025_challenge_task_instances

        logger.info("Fetching BEHAVIOR-1K assets into %s", data_path)
        asset_utils.download_omnigibson_robot_assets()
        asset_utils.download_behavior_1k_assets(accept_license=True)
        download_instances()

    def _make_env(self, task_name: str) -> Any:
        """Build a fresh OmniGibson env for *task_name*."""
        # Isaac Sim's SimulationApp.__init__ calls signal.signal(SIGINT, ...) which raises ValueError
        # when invoked from a non-main thread — but we *must* off-load env construction to a worker
        # so the orchestrator's asyncio loop survives.  The handler installed at our main-thread
        # import of omnigibson is already in place, so it's safe to no-op the additional registration.
        import signal as _signal
        import threading

        _orig_signal = None
        if threading.current_thread() is not threading.main_thread():
            _orig_signal = _signal.signal
            setattr(_signal, "signal", lambda *a, **kw: None)

        try:
            return self._make_env_inner(task_name)
        finally:
            if _orig_signal is not None:
                setattr(_signal, "signal", _orig_signal)

    def _make_env_inner(self, task_name: str) -> Any:
        import omnigibson as og
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        # v3.9+: ``Environment.close()`` is a no-op, so after a task switch the previous
        # scene is still loaded and og.sim is still playing — a fresh ``og.Environment()``
        # dies with "Simulator must be stopped before loading scene!".  ``og.clear()``
        # wipes the stage and relaunches og.sim in its initial (stopped) state.  It must
        # run here, inside the signal-handler patch, because relaunching registers SIGINT.
        if og.sim is not None and og.sim.scenes:
            og.clear()

        og_teleop_cfg, og_teleop_utils = _import_og_teleop()
        eval_utils = _import_eval_utils()

        # The official eval disables a curated set of transition rules to match the data-collection setup.
        for rule in og_teleop_cfg.DISABLED_TRANSITION_RULES:
            rule.ENABLED = False

        assert self._available_tasks is not None
        task_cfg = self._available_tasks[task_name][0]
        cfg = eval_utils.generate_basic_environment_config(task_name=task_name, task_cfg=task_cfg)

        if self._partial_scene_load:
            relevant_rooms = og_teleop_utils.get_task_relevant_room_types(activity_name=task_name)
            relevant_rooms = og_teleop_utils.augment_rooms(relevant_rooms, task_cfg["scene_model"], task_name)
            cfg["scene"]["load_room_types"] = relevant_rooms

        robot_cfg = self._generate_robot_config(og_teleop_utils, task_name=task_name, task_cfg=task_cfg)
        # Same key set as r1pro.yaml's ``proprio_obs`` on v3.9+; on ≤ v3.7.x this mirrors the
        # official eval's overrides.
        robot_cfg["obs_modalities"] = ["proprio", "rgb"]
        robot_cfg["proprio_obs"] = list(eval_utils.PROPRIOCEPTION_INDICES["R1Pro"].keys())
        if self._demo_parity_sensors:
            # Match the demo-collection render settings (OmniGibson
            # scripts/learning/replay_obs.py, which produced 2026-challenge-demos):
            # wrists 480 sq at the default ~63 deg HFOV, zed head cam 720 sq at
            # horizontal_aperture 40.0 (~99 deg HFOV). Without this, r1pro.yaml's
            # eval defaults render all cams 1080 sq at ~63 deg — a severe visual
            # domain shift for any policy trained on the challenge demos (the
            # official Evaluator patches the aperture + resolutions too, via
            # EVAL_HEAD_HORIZONTAL_APERTURE and RGBDFullResWrapper).
            sensor_config = robot_cfg.setdefault("sensor_config", {})
            sensor_config.setdefault("VisionSensor", {}).setdefault("sensor_kwargs", {}).update(
                {"image_height": 480, "image_width": 480}
            )
            sensor_config.setdefault("zed_link:Camera:0", {}).setdefault("sensor_kwargs", {}).update(
                {"horizontal_aperture": 40.0, "image_height": 720, "image_width": 720}
            )
        cfg["robots"] = [robot_cfg]

        if self._max_steps is not None:
            cfg["task"]["termination_config"]["max_steps"] = self._max_steps
        cfg["task"]["include_obs"] = False

        env = og.Environment(configs=cfg)
        # Teleop collection, demo replay, and the official Evaluator all pin the
        # base mass (joylo og_robot.py / evaluator.py); the base is velocity-
        # controlled, so whole-body dynamics diverge without it.
        env.robots[0].base_footprint_link.mass = 250.0
        wrapper_cfg = OmegaConf.create({"_target_": self._env_wrapper_target})
        env = instantiate(wrapper_cfg, env=env)
        return env

    @staticmethod
    def _generate_robot_config(og_teleop_utils: Any, task_name: str, task_cfg: dict) -> dict:
        """Build the R1Pro robot config across BEHAVIOR-1K versions.

        ≤ v3.7.x ships ``og_teleop_utils.generate_robot_config(task_name=..., task_cfg=...)``.
        v3.9 repurposed that helper for teleop (new required ``robot_type``/``robot_name`` params)
        and moved the eval robot config into a checked-in ``omnigibson/eval/r1pro.yaml``, with the
        task-specific start pose injected from ``task_cfg`` — mirroring the official
        ``Evaluator._build_robot_config``.
        """
        import inspect

        fn = getattr(og_teleop_utils, "generate_robot_config", None)
        if fn is not None and "robot_type" not in inspect.signature(fn).parameters:
            return fn(task_name=task_name, task_cfg=task_cfg)  # ≤ v3.7.x

        import omnigibson.eval as og_eval
        from omegaconf import OmegaConf

        yaml_path = Path(og_eval.__file__).parent / "r1pro.yaml"
        robot_cfg = OmegaConf.to_container(OmegaConf.load(yaml_path), resolve=True)
        assert isinstance(robot_cfg, dict)
        # The ``eval:`` block (camera role names etc.) is Evaluator-side config, not part of the
        # og.Environment robot spec.
        robot_cfg.pop("eval", None)
        robot_cfg["position"] = task_cfg["robot_start_position"]
        robot_cfg["orientation"] = task_cfg["robot_start_orientation"]
        return robot_cfg

    # ------------------------------------------------------------------
    # Benchmark ABC
    # ------------------------------------------------------------------

    def get_tasks(self) -> list[Task]:
        # Avoid booting Isaac Sim during config validation: defer the
        # import-side-effect until we actually have a chance to run.
        return [{"name": _humanize(t), "task_name": t, "suite": "behavior_1k"} for t in self._task_names]

    def reset(self, task: Task) -> Any:
        self._init_og()
        task_name = task["task_name"]
        if self._env is None or self._current_task_name != task_name:
            if self._env is not None:
                try:
                    self._env.close()
                except Exception:
                    logger.exception("Failed to close previous OmniGibson env")
            self._env = self._make_env(task_name)
            self._current_task_name = task_name
        obs, _ = self._env.reset()
        # Optional per-instance TRO state load (matches official ``Evaluator.load_task_instance``).
        # When unset, BehaviorTask uses its default instance (idx 0) — the env still runs, but object
        # placements may diverge from a particular demo.  When a list is provided, sweep instances by
        # ``episode_idx`` so consecutive episodes hit different recorded states (the 50-task ×
        # 10-instance challenge protocol).
        instance_id: int | None = None
        if self._task_instance_ids is not None:
            episode_idx = int(task.get("episode_idx", 0))
            instance_id = self._task_instance_ids[episode_idx % len(self._task_instance_ids)]
            obs = self._load_task_instance(instance_id)
        self._record_obs(obs, task_instance_id=instance_id)
        return obs

    def _load_task_instance(self, instance_id: int) -> Any:
        """Apply per-instance object/robot state JSON, then re-fetch obs.

        Ports the official ``Evaluator.load_task_instance`` (public-test branch), supporting both
        dataset layouts:

        - ≤ v3.7.x: ``get_task_instance_path(scene)`` returns a directory; the tro_state JSON lives
          at ``json/<scene>_task_<activity>_instances/<...>-tro_state.json`` beneath it.
        - v3.9+: ``get_task_instance_path(scene, rel, mode=...)`` resolves the full path itself
          (2026-challenge layout, ``mode`` ∈ train/public_test/hidden_test) and returns ``None``
          when the instance is absent.

        Not ported from the v3.9 Evaluator: the light-toggle synchronizer it engages for the
        ``turning_out_all_lights_before_sleep`` task.
        """
        import inspect
        import json
        import os

        import omnigibson as og
        from omnigibson.utils.asset_utils import get_task_instance_path
        from omnigibson.utils.python_utils import recursively_convert_to_torch

        env = self._env
        task = env.task
        scene_model = task.scene_name
        tro_filename = task.get_cached_activity_scene_filename(
            scene_model=scene_model,
            activity_name=task.activity_name,
            activity_definition_id=task.activity_definition_id,
            activity_instance_id=instance_id,
        )
        if "mode" in inspect.signature(get_task_instance_path).parameters:  # v3.9+
            tro_file_path = get_task_instance_path(
                scene_model,
                f"{scene_model}_task_{task.activity_name}_instances/{tro_filename}-tro_state",
                mode=self._task_instance_mode,
            )
            if tro_file_path is None:
                raise FileNotFoundError(
                    f"BEHAVIOR-1K instance {instance_id} ({self._task_instance_mode}) not found for "
                    f"{task.activity_name} in scene {scene_model}"
                )
        else:  # ≤ v3.7.x
            tro_file_path = os.path.join(
                get_task_instance_path(scene_model),
                f"json/{scene_model}_task_{task.activity_name}_instances/{tro_filename}-tro_state.json",
            )
        with open(tro_file_path, "r") as f:
            tro_state = recursively_convert_to_torch(json.load(f))

        robot = env.scene.object_registry("name", "robot_r1")
        for tro_key, tro_substate in tro_state.items():
            if tro_key == "robot_poses":
                if robot is None:
                    raise RuntimeError("BEHAVIOR-1K _load_task_instance: robot 'robot_r1' not found in scene")
                # ≤ v3.7.x files key poses by exact model name ("R1Pro"); v3.9+ lowercases and may
                # provide a generic "robot" entry.  Case-insensitive match covers both.
                poses_by_model = {str(k).lower(): v for k, v in tro_substate.items()}
                model_name = getattr(robot, "model_name", None) or getattr(robot, "model", None)
                for candidate in ("robot", str(model_name).lower()):
                    if candidate in poses_by_model:
                        pose0 = poses_by_model[candidate][0]
                        break
                else:
                    raise KeyError(
                        f"BEHAVIOR-1K instance {instance_id}: no presampled robot pose "
                        f"for robot model {model_name!r}; keys={list(tro_substate)}"
                    )
                robot.set_position_orientation(pose0["position"], pose0["orientation"])
                env.scene.write_task_metadata(key=tro_key, data=tro_substate)
            else:
                task.object_scope[tro_key].load_state(tro_substate, serialized=False)

        # Settle objects so loaded poses are stable before evaluation.
        for _ in range(25):
            og.sim.step_physics()
            for entity in task.object_scope.values():
                # hasattr guard: v3.9 particle systems (e.g. MacroVisualParticleSystem in
                # clean_*/wash_* tasks) sit in object_scope without is_system OR keep_still.
                if entity is not None and getattr(entity, "exists", True) and hasattr(entity, "keep_still"):
                    entity.keep_still()

        env.scene.update_initial_file()
        env.scene.reset()

        # Re-fetch the observation after the state load so the model server sees the post-load
        # images / proprio.
        obs, _ = env.get_obs()
        return obs

    def step(self, action: Action) -> StepResult:
        import torch as th

        raw = action.get("actions", action.get("action"))
        tensor = th.as_tensor(raw, dtype=th.float32).flatten()
        if tensor.shape[0] != R1PRO_ACTION_DIM:
            raise ValueError(f"BEHAVIOR-1K expects a {R1PRO_ACTION_DIM}-D R1Pro joint action, got {tensor.shape[0]}D.")

        assert self._env is not None
        obs, reward, terminated, truncated, info = self._env.step(tensor, n_render_iterations=1)
        info = dict(info)
        info["truncated"] = bool(truncated)
        done = bool(terminated) or bool(truncated)
        done_info = info.get("done") or {}
        success = bool(done_info.get("success", False))

        self._record_obs(
            obs,
            action=tensor.tolist(),
            reward=float(reward),
            done=done,
            terminated=bool(terminated),
            truncated=bool(truncated),
            success=success,
        )

        return StepResult(obs=obs, reward=float(reward), done=done, info=info)

    def _record_obs(self, raw_obs: Any, **step_fields: Any) -> None:
        """Record one native-resolution video frame per camera plus ONE step row.

        The step row carries the caller's fields (action/reward/... from ``step()``,
        instance info from ``reset()``) field-unioned with the post-observation 61-D
        proprio and a wall-clock timestamp. Exactly one ``record_step`` call per env
        tick keeps step_ids aligned: row 0 = pre-action state, row k>=1 = the action
        applied at tick k-1 plus the state it produced.
        """
        flatten_obs_dict = _import_eval_utils().flatten_obs_dict

        flat = flatten_obs_dict(raw_obs)
        for cam in self._camera_names:
            value = flat.get(R1PRO_CAMERAS[cam] + RGB_SUFFIX)
            if value is None:
                continue
            if hasattr(value, "cpu"):
                value = value.cpu().numpy()
            arr = np.asarray(value, dtype=np.uint8)
            if arr.ndim == 3 and arr.shape[-1] == 4:
                arr = arr[..., :3]
            self._recorder.record_video(np.ascontiguousarray(arr), camera=cam)

        proprio = flat.get(PROPRIO_KEY)
        if proprio is not None:
            if hasattr(proprio, "cpu"):
                proprio = proprio.cpu().numpy()
            step_fields["proprio"] = np.asarray(proprio, dtype=np.float32).tolist()
        self._recorder.record_step(wall_time=time.time(), **step_fields)

    def make_obs(self, raw_obs: Any, task: Task) -> Observation:
        flatten_obs_dict = _import_eval_utils().flatten_obs_dict

        flat = flatten_obs_dict(raw_obs)

        images: dict[str, np.ndarray] = {}
        for cam in self._camera_names:
            key = R1PRO_CAMERAS[cam] + RGB_SUFFIX
            if key not in flat:
                continue
            value = flat[key]
            if hasattr(value, "cpu"):  # torch.Tensor
                value = value.cpu().numpy()
            arr = np.asarray(value, dtype=np.uint8)
            # OmniGibson VisionSensor returns (H, W, 4) RGBA — drop alpha.
            if arr.ndim == 3 and arr.shape[-1] == 4:
                arr = arr[..., :3]
            images[cam] = np.ascontiguousarray(arr)

        out: Observation = {
            "images": images,
            "task_description": task["name"],
        }

        if self._send_proprio:
            proprio = flat.get(PROPRIO_KEY)
            if proprio is not None:
                if hasattr(proprio, "cpu"):
                    proprio = proprio.cpu().numpy()
                states = np.asarray(proprio, dtype=np.float32)
                if self._send_base_yaw:
                    states = np.concatenate([states, self._base_yaw_sincos()])
                out["states"] = states

        return out

    def _base_yaw_sincos(self) -> np.ndarray:
        """``[sin(yaw), cos(yaw)]`` of the robot base in the world frame.

        Extends the 61-D proprio to the 63-D contract of the pi behavior server
        (docs/pi-behavior/issues/base-qvel-frame-mismatch.md): v3.9 rotates
        ``base_qvel`` into the robot frame using this yaw, and the 61-D vector
        carries no yaw entry, so the server cannot restore the 2025 odom-frame
        convention unless the client sends it. Yaw is read from the robot's root
        pose — the same source v3.9's ``_get_base_qvel_for_proprioception`` uses.
        """
        if self._env is None or not getattr(self._env, "robots", None):
            # ``vla-eval test`` stub path: identity yaw keeps the server's
            # unrotation a no-op instead of crashing on a missing env.
            return np.array([0.0, 1.0], dtype=np.float32)
        _, orn = self._env.robots[0].get_position_orientation()
        if hasattr(orn, "cpu"):
            orn = orn.cpu().numpy()
        x, y, z, w = np.asarray(orn, dtype=np.float64).tolist()
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return np.array([np.sin(yaw), np.cos(yaw)], dtype=np.float32)

    def check_done(self, step_result: StepResult) -> bool:
        return step_result.done

    def get_step_result(self, step_result: StepResult) -> EpisodeResult:
        done_info = step_result.info.get("done", {}) or {}
        success = bool(done_info.get("success", False))
        return {"success": success}

    def get_metadata(self) -> dict[str, Any]:
        return {
            "action_dim": R1PRO_ACTION_DIM,
            "max_steps": self._max_steps if self._max_steps is not None else 5000,
            "robot": "R1Pro",
            "n_tasks": len(self._task_names),
        }

    def cleanup(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                logger.exception("BEHAVIOR-1K env close failed")
            self._env = None
        # Intentionally NOT calling ``omnigibson.shutdown()`` here: Isaac Sim's shutdown path can hang
        # for many minutes (waiting on hydra texture cleanup, render contexts, etc.) which prevents
        # the orchestrator from writing the result JSON at the end of the run.  Process exit reclaims
        # everything; leaving Isaac Sim alone is the lesser evil.

    # Async bridge override: run sync reset()/step() on a worker thread.  Booting Isaac Sim from the
    # orchestrator's main thread tears down the running asyncio event loop (SimulationApp installs
    # its own), which makes the next ``await conn.act(...)`` raise NoEventLoopError.  Off-loading
    # to ``anyio.to_thread.run_sync`` keeps the orchestrator loop intact while Isaac Sim does its
    # synchronous work.

    async def start_episode(self, task: Task, recorder: EpisodeRecorder | None = None) -> None:
        self._t0 = time.monotonic()
        self._task = task
        self._recorder = recorder or NullEpisodeRecorder()
        # Run imports + signal-handler registration on the main thread (Python's signal module forbids
        # setting handlers from a worker thread, and OmniGibson registers SIGINT during its top-level
        # ``__init__.py``).  Only the env construction / reset itself is offloaded to the worker
        # thread, which is what actually trashes the asyncio event loop.
        self._init_og()
        raw_obs = await _run_in_thread(self.reset, task)
        self._last_result = StepResult(obs=raw_obs, reward=0.0, done=False, info={})

    async def apply_action(self, action: Action) -> None:
        self._last_result = await _run_in_thread(self.step, action)

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {
            "joints": DimSpec("joints", R1PRO_ACTION_DIM, "joint_positions_r1pro"),
        }

    def get_observation_spec(self) -> dict[str, DimSpec]:
        spec: dict[str, DimSpec] = {"language": LANGUAGE}
        for cam in self._camera_names:
            spec[cam] = IMAGE_RGB
        if self._send_proprio:
            spec["state"] = RAW
        return spec
