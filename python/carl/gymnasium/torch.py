import math
import numpy as np
import torch as th
import torch.nn.functional as F

from typing import Any
from collections.abc import Callable, Iterable, Mapping

import gymnasium as gym
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

import carl

from .action import CARLActionCodec
from .state import (
    BOOST_PAD_POSITIONS,
    CARLObservation,
    CARLResetState,
    REGULATION_TICKS,
    CarlState,
    StepContext,
    RewardResult,
)

from ..events import BallTouchBatch, CarlEvents

RewardFunction = Callable[[StepContext], th.Tensor | RewardResult]
ResetState = CARLResetState | Mapping[str, th.Tensor]
ResetStateProvider = Callable[[th.Tensor], ResetState | None]


def _forward_up_to_quat(
    forward: th.Tensor, up: th.Tensor, *, validate: bool = True,
) -> th.Tensor:
    """Convert car axes to [x, y, z, w] quaternions."""
    right = th.linalg.cross(up, forward, dim=-1)

    if validate:
        if not th.isfinite(forward).all() or not th.isfinite(up).all():
            raise ValueError("car forward and up directions must be finite")

        for axis in (forward, right):
            if (axis.square().sum(dim=-1) < 1e-8).any():
                raise ValueError("car forward and up directions must define a rotation")

    forward = F.normalize(forward, dim=-1)
    right = F.normalize(right, dim=-1)
    up = th.linalg.cross(forward, right, dim=-1)
    matrix = th.stack((forward, right, up), dim=-1)

    xx, yy, zz = matrix[..., 0, 0], matrix[..., 1, 1], matrix[..., 2, 2]
    xy, yz, zx = matrix[..., 0, 1], matrix[..., 1, 2], matrix[..., 2, 0]
    yx, zy, xz = matrix[..., 1, 0], matrix[..., 2, 1], matrix[..., 0, 2]

    quat = th.stack((
        (1 + xx + yy + zz).clamp_min(0).sqrt(),
        th.copysign((1 + xx - yy - zz).clamp_min(0).sqrt(), zy - yz),
        th.copysign((1 - xx + yy - zz).clamp_min(0).sqrt(), xz - zx),
        th.copysign((1 - xx - yy + zz).clamp_min(0).sqrt(), yx - xy),
    ), dim=-1)

    quat = F.normalize(quat, dim=-1)

    return th.cat((quat[..., 1:], quat[..., :1]), dim=-1)


def _ticks(
    ticks:   int | None,
    seconds: float | None,
    default: int | None,
) -> int | None:
    """Resolve a tick/seconds timeout pair."""

    if ticks is not None and seconds is not None:
        raise ValueError("Specify ticks or seconds, not both")
    if seconds is not None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Timeout seconds must be positive and finite")
        ticks = math.ceil(seconds * carl.PHYS_TICKS_PER_SECOND)
    if ticks is not None and ticks < 1:
        raise ValueError("Timeout ticks must be positive")

    return default if ticks is None else ticks


class CARLTorchVectorEnv(VectorEnv):
    """Torch vector environment with optional fixed-shape reset providers.

    ``masked_resets=True`` calls the provider on every step, including when no
    arena is done. Return full-size tensors and ``reset_mask`` in a CARLResetState
    or mapping. Selection stays on the GPU; providers may also return None.
    Input storage must not be modified until CARL's stream has finished reading it.
    """

    metadata = {"render_modes": [], "autoreset_mode": AutoresetMode.SAME_STEP}
    render_mode = spec = None

    def __init__(
        self,
        n_sim:                    int,
        n_blue:                   int,
        n_orange:                 int,
        seed:                     int = 0,
        frameskip:                int = 8,
        max_ticks:                int = REGULATION_TICKS,
        *,
        overtime_timeout_ticks:   int | None = None,
        overtime_timeout_seconds: float | None = None,
        no_touch_timeout_ticks:   int | None = None,
        no_touch_timeout_seconds: float | None = None,
        invert_orange:            bool = True,
        normalize:                bool = False,
        previous_controls:        bool = False,
        boost_pad_timers:         bool = False,
        copy_outputs:             bool = True,
        synchronize:              bool = False,
        reward_funcs:             Iterable[RewardFunction] | None = None,
        reward_scale:             float = 1.0,
        reset_state_provider:     ResetStateProvider | None = None,
        termination_manager:      Any | None = None,
        masked_resets:            bool = False,
        defer_episode_reporting:  bool = False,
        discrete_actions:         bool = False,
        capture_ball_touches:     bool = False,
        capture_events:           bool = False,
        pack_state:               bool = True,
        transition_obs_done_only: bool = False,
        track_episode_reports:    bool = True,
    ) -> None:
        super().__init__()

        if max_ticks < 1 or reward_scale <= 0:
            raise ValueError("max_ticks and reward_scale must be positive")

        self.n_sim = n_sim
        self.device = th.device("cuda:0")
        self.closed = False
        self._seed = seed
        self._copy_outputs = copy_outputs
        self._synchronize = synchronize
        self.reward_funcs = list(reward_funcs or ())
        self.reward_scale = reward_scale
        self.reset_state_provider = reset_state_provider
        self.termination_manager = termination_manager

        if termination_manager is not None and termination_manager.provider is not reset_state_provider:
            raise ValueError("termination manager must use the environment's reset provider")

        if termination_manager is not None:
            if (n_blue, n_orange) != (1, 0) or termination_manager.runtime.n_sim != n_sim:
                raise ValueError("training exercises require matching simulations in 1v0")
            if not capture_events:
                raise ValueError("training exercises require capture_events=True")
            if termination_manager.runtime.pack.needs_touch and not capture_ball_touches:
                raise ValueError("surface-qualified touches require capture_ball_touches=True")
        self.masked_resets = masked_resets
        self.defer_episode_reporting = defer_episode_reporting
        self._track_episode_reports = track_episode_reports
        self._episode_reports: list[tuple[th.Tensor, th.Tensor, th.Tensor]] = []
        self.discrete_actions = discrete_actions
        self.capture_ball_touches = capture_ball_touches
        self.capture_events = capture_events
        self._events: CarlEvents | None = None
        self._state: CarlState | None = None
        self._observation: CARLObservation | None = None

        needs_state = bool(self.reward_funcs) or (
            termination_manager is not None and termination_manager.runtime.pack.needs_state
        )
        effective_pack_state = pack_state or needs_state
        effective_done_only = transition_obs_done_only and not self.reward_funcs

        self._env = carl.Env(
            n_sim=n_sim,
            n_blue=n_blue,
            n_orange=n_orange,
            seed=seed,
            frameskip=frameskip,
            invert_orange=invert_orange,
            normalize=normalize,
            previous_controls=previous_controls,
            capture_ball_touches=capture_ball_touches,
            capture_events=capture_events,
            boost_pad_timers=boost_pad_timers,
            pack_state=effective_pack_state,
            transition_obs_done_only=effective_done_only,
        )
        self._stream = th.cuda.ExternalStream(self._env.stream, device=self.device)
        self._to_carl_event = th.cuda.Event()
        self._from_carl_event = th.cuda.Event()

        self._obs_view = th.from_dlpack(self._env.get_obs())
        self._transition_obs_view = th.from_dlpack(self._env.get_transition_obs())
        self._rewards_view = th.from_dlpack(self._env.get_rewards())
        self._dones_view = th.from_dlpack(self._env.get_dones())
        self._transition_score_diff_view = th.from_dlpack(
            self._env.get_transition_score_difference()
        )
        self._transition_episode_ticks_view = th.from_dlpack(
            self._env.get_transition_episode_ticks()
        )
        self._transition_overtime_view = th.from_dlpack(
            self._env.get_transition_overtime()
        )
        self._transition_car_touches_view = th.from_dlpack(
            self._env.get_transition_car_touches()
        )
        self._env.max_ticks = max_ticks
        self._env.overtime_timeout_ticks = _ticks(
            overtime_timeout_ticks, overtime_timeout_seconds, REGULATION_TICKS
        )
        self._env.no_touch_timeout_ticks = _ticks(
            no_touch_timeout_ticks, no_touch_timeout_seconds, 0
        )

        self.n_cars = self._env.n_cars
        self.n_envs = n_sim * self.n_cars
        self._team_sign = th.tensor(
            [1] * n_blue + [-1] * n_orange,
            dtype=th.float32,
            device=self.device,
        )
        self._boost_pad_positions = th.tensor(
            BOOST_PAD_POSITIONS, dtype=th.float32, device=self.device
        )
        self.action_codec = (
            CARLActionCodec(previous_controls=previous_controls).to(self.device) if discrete_actions else None
        )

        self._episode_return = th.zeros(self.n_envs, device=self.device)
        self._episode_length = th.zeros(self.n_envs, dtype=th.int64, device=self.device)
        self._score_difference = th.zeros(n_sim, dtype=th.int32, device=self.device)
        self._episode_ticks = th.zeros(n_sim, dtype=th.int32, device=self.device)
        self._overtime = th.zeros(n_sim, dtype=th.bool, device=self.device)

        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (self._env.obs_dim,), np.float32
        )

        if discrete_actions:
            self.single_action_space = gym.spaces.MultiDiscrete(
                np.asarray(carl.ACTION_NVECS, dtype=np.int64)
            )
        else:
            self.single_action_space = gym.spaces.Box(
                low=np.asarray(carl.CONTINUOUS_ACTION_LOW, dtype=np.float32),
                high=np.asarray(carl.CONTINUOUS_ACTION_HIGH, dtype=np.float32),
            )

        self.observation_space = batch_space(self.single_observation_space, self.n_envs)
        self.action_space = batch_space(self.single_action_space, self.n_envs)

    def _check_open(self) -> None:
        if self.closed:
            raise RuntimeError("Environment is closed")

    def _wait_current(self) -> None:
        if self._synchronize:
            th.cuda.synchronize(self.device)
        else:
            current = th.cuda.current_stream(self.device)
            self._to_carl_event.record(current)
            self._stream.wait_event(self._to_carl_event)

    def _wait_carl(self) -> None:
        if self._synchronize:
            th.cuda.synchronize(self.device)
        else:
            current = th.cuda.current_stream(self.device)
            self._from_carl_event.record(self._stream)
            current.wait_event(self._from_carl_event)

    def _sync(self) -> None:
        if self._synchronize:
            th.cuda.synchronize(self.device)
        else:
            self._wait_current()
            self._wait_carl()

    def _tensor(
        self,
        capsule: object,
        *,
        copy:    bool | None = None,
    ) -> th.Tensor:
        x = th.from_dlpack(capsule)
        should_copy = self._copy_outputs if copy is None else copy
        return x.clone() if should_copy else x

    def _view(self, tensor: th.Tensor, *, copy: bool | None = None) -> th.Tensor:
        should_copy = self._copy_outputs if copy is None else copy
        return tensor.clone() if should_copy else tensor

    def _carl_state(self, capsule: object) -> CarlState:
        return CarlState.from_raw(
            self._tensor(capsule, copy=True),
            self.n_cars,
            self._boost_pad_positions,
            self._team_sign,
        )

    def _observe(self, *, sync: bool = True) -> CARLObservation:
        if sync:
            self._wait_carl()
        if self.capture_events or self.capture_ball_touches:
            self._env.events.acquire(th.cuda.current_stream(self.device).cuda_stream)
        obs = self._view(self._obs_view).view(self.n_envs, self._env.obs_dim)
        observation = CARLObservation.from_tensor(obs, self.n_cars)
        self._state = self._carl_state(self._env.get_state()) if self.reward_funcs else None
        self._observation = observation if self.reward_funcs else None

        return observation

    def _apply_reset_state(self, reset_mask: th.Tensor) -> bool:
        if self.reset_state_provider is None:
            return False

        if not self.masked_resets and not reset_mask.any():
            return False

        state = self.reset_state_provider(reset_mask)
        if state is None:
            return False

        if isinstance(state, CARLResetState):
            return self._apply_typed_reset_state(state, reset_mask)

        return self._apply_mapping_reset_state(state, reset_mask)

    def _reset_selection(self, mask: th.Tensor, eligible: th.Tensor) -> th.Tensor:
        if (mask.shape != (self.n_sim,) or mask.dtype != th.bool
                or mask.device != eligible.device):
            raise ValueError("reset_mask must be bool [n_sim] on the environment device")

        return (mask & eligible).contiguous()

    def _apply_mapping_reset_state(
        self, state: Mapping[str, th.Tensor], reset_mask: th.Tensor,
    ) -> bool:
        indices = None
        mask = None

        if "reset_mask" in state:
            if "simulation_indices" in state:
                raise ValueError("specify reset_mask or simulation_indices, not both")

            mask = self._reset_selection(state["reset_mask"], reset_mask)
        else:
            if self.masked_resets:
                raise ValueError("masked reset providers must supply reset_mask")

            indices = state.get("simulation_indices")
            if indices is None:
                indices = reset_mask.nonzero(as_tuple=True)[0]

            if not indices.numel():
                return False

            indices = indices.contiguous()

        source_indices = (
            state["source_indices"].contiguous()
            if "source_indices" in state else None
        )

        self._env.apply_reset_state(
            state["ball_position"].contiguous(),
            state["ball_velocity"].contiguous(),
            state["ball_angular_velocity"].contiguous(),
            state["car_position"].contiguous(),
            state["car_rotation"].contiguous(),
            state["car_velocity"].contiguous(),
            state["car_angular_velocity"].contiguous(),
            state["car_demoed"].contiguous(),
            car_boost=(
                state["car_boost"].contiguous()
                if "car_boost" in state else None
            ),
            car_internal_state=(
                state["car_internal_state"].contiguous()
                if "car_internal_state" in state else None
            ),
            blue_score=(
                state["blue_score"].contiguous() if "blue_score" in state else None
            ),
            orange_score=(
                state["orange_score"].contiguous() if "orange_score" in state else None
            ),
            episode_ticks=(
                state["episode_ticks"].contiguous() if "episode_ticks" in state else None
            ),
            simulation_indices=indices,
            reset_mask=mask,
            source_indices=source_indices,
        )
        return True

    def _apply_typed_reset_state(
        self,
        state:      CARLResetState,
        reset_mask: th.Tensor,
    ) -> bool:
        masked = state.reset_mask is not None
        if self.masked_resets and not masked:
            raise ValueError("masked reset providers must supply reset_mask")

        state.validate(reset_mask, self.n_cars)
        if not masked and not state.simulation_indices.numel():
            return False

        ball, cars = state.physical()
        rotation = _forward_up_to_quat(
            cars.forward, cars.up, validate=not masked,
        ).contiguous()

        indices = None if masked else state.simulation_indices.contiguous()
        mask = self._reset_selection(state.reset_mask, reset_mask) if masked else None

        self._env.apply_reset_state(
            ball.position.contiguous(), ball.velocity.contiguous(),
            ball.angular_velocity.contiguous(),
            cars.position.contiguous(), rotation, cars.velocity.contiguous(),
            cars.angular_velocity.contiguous(), cars.demoed.contiguous(),
            car_boost=cars.boost.contiguous(),
            car_internal_state=(
                state.car_internal_state.contiguous()
                if state.car_internal_state is not None else None
            ),
            blue_score=(
                state.match.blue_score.contiguous() if state.match is not None else None
            ),
            orange_score=(
                state.match.orange_score.contiguous() if state.match is not None else None
            ),
            episode_ticks=(
                state.match.episode_ticks.contiguous() if state.match is not None else None
            ),
            simulation_indices=indices,
            reset_mask=mask,
        )
        return True

    def _clear_sim_stats(self, mask: th.Tensor | None = None) -> None:
        if mask is None:
            self._episode_reports.clear()
            self._episode_return.zero_()
            self._episode_length.zero_()
            self._score_difference.zero_()
            self._episode_ticks.zero_()
            self._overtime.zero_()
        else:
            self._score_difference.masked_fill_(mask, 0)
            self._episode_ticks.masked_fill_(mask, 0)
            self._overtime.masked_fill_(mask, False)

    def _per_car(self, x: th.Tensor) -> th.Tensor:
        return x[:, None].expand(-1, self.n_cars).reshape(self.n_envs)

    def register_reward(self, reward_function: RewardFunction) -> RewardFunction:
        self.reward_funcs.append(reward_function)
        self._env.pack_state = True
        self._env.transition_obs_done_only = False
        return reward_function

    @property
    def transition_car_touches(self) -> th.Tensor:
        self._check_open()
        return self._view(self._transition_car_touches_view)

    def action_mask(self, observation: th.Tensor) -> th.Tensor:
        if self.action_codec is None:
            raise RuntimeError("continuous controls do not use a categorical action mask")
        return self.action_codec.mask(observation)

    @property
    def events(self) -> CarlEvents:
        self._check_open()
        if self._events is None:
            raise RuntimeError("reset or step must be called before reading events")
        return self._events.wait()

    def get_ball_touches(self) -> BallTouchBatch:
        if not self.capture_ball_touches:
            raise RuntimeError("ball-touch capture requires capture_ball_touches=True")
        return self.events.ball_touches

    def _custom_reward(
        self,
        actions: th.Tensor,
    ) -> tuple[th.Tensor, dict[str, list[Any]]]:
        if self._state is None or self._observation is None:
            raise RuntimeError("reset must be called before using custom rewards")

        current_observation = CARLObservation.from_tensor(
            self._tensor(self._env.get_transition_obs()).view(
                self.n_envs,
                self._env.obs_dim,
            ),
            self.n_cars,
        )
        context = StepContext(
            current=self._carl_state(self._env.get_transition_state()),
            previous=self._state,
            current_observation=current_observation,
            previous_observation=self._observation,
            events=self.events,
            actions=actions,
            score_difference=self._score_difference,
            episode_ticks=self._episode_ticks,
            overtime=self._overtime,
        )

        reward = th.zeros((self.n_sim, self.n_cars), device=self.device)
        info: dict[str, list[Any]] = {}

        for func in self.reward_funcs:
            result = func(context)
            if isinstance(result, RewardResult):
                info.update(result.info)
                result = result.reward
            if result.shape != reward.shape:
                raise ValueError(f"Reward must have shape {tuple(reward.shape)}")
            reward += result

        return (reward * self.reward_scale).reshape(self.n_envs), info

    def reset(
        self,
        *,
        seed:    int | None = None,
        options: dict[str, Any] | None = None,
    ) -> th.Tensor:
        self._check_open()
        if seed is not None and seed != self._seed:
            raise ValueError("CARL's seed is constructor-only")
        if options:
            raise NotImplementedError("CARL reset options are not supported")

        self._sync()
        self._env.reset()
        reset_mask = th.ones(self.n_sim, dtype=th.bool, device=self.device)
        self._apply_reset_state(reset_mask)

        if self.termination_manager is not None:
            self.termination_manager.reset(reset_mask)
        self._clear_sim_stats()
        ended = th.zeros(self.n_sim, dtype=th.bool, device=self.device)
        self._events = CarlEvents.from_native(
            self._env.events,
            score_delta = th.zeros(self.n_sim, device=self.device),
            done        = ended,
            terminated  = ended,
            truncated   = ended,
        )

        return self._observe()

    def set_ball(
        self,
        position:           th.Tensor,
        velocity:           th.Tensor,
        angular_velocity:   th.Tensor,
        *,
        simulation_indices: th.Tensor | None = None,
    ) -> th.Tensor:
        self._check_open()
        self._sync()
        self._env.set_ball(
            position.contiguous(),
            velocity.contiguous(),
            angular_velocity.contiguous(),
            simulation_indices=(
                simulation_indices.contiguous()
                if simulation_indices is not None else None
            ),
        )

        return self._observe()

    def set_car(
        self,
        position:           th.Tensor,
        rotation:           th.Tensor,
        velocity:           th.Tensor,
        angular_velocity:   th.Tensor,
        demoed:             th.Tensor,
        *,
        boost:              th.Tensor | None = None,
        internal_state:     th.Tensor | None = None,
        simulation_indices: th.Tensor | None = None,
    ) -> th.Tensor:
        self._check_open()
        self._sync()
        self._env.set_car(
            position.contiguous(),
            rotation.contiguous(),
            velocity.contiguous(),
            angular_velocity.contiguous(),
            demoed.contiguous(),
            boost=boost.contiguous() if boost is not None else None,
            internal_state=(
                internal_state.contiguous()
                if internal_state is not None else None
            ),
            simulation_indices=(
                simulation_indices.contiguous()
                if simulation_indices is not None else None
            ),
        )

        return self._observe()

    def step(
        self,
        actions: th.Tensor | np.ndarray,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor, dict[str, Any]]:
        self._check_open()

        dtype = th.int32 if self.discrete_actions else th.float32
        actions = th.as_tensor(actions, dtype=dtype, device=self.device).contiguous()
        action_dim = len(carl.ACTION_NVECS)

        if actions.shape != (self.n_envs, action_dim):
            raise ValueError(f"Expected actions shaped {(self.n_envs, action_dim)}")

        actions = actions.view(self.n_sim, self.n_cars, action_dim)

        self._wait_current()

        if self.discrete_actions:
            self._env.step(actions)
        else:
            self._env.step_continuous(actions)

        self._wait_carl()

        if self.capture_events or self.capture_ball_touches:
            self._env.events.acquire(th.cuda.current_stream(self.device).cuda_stream)
        score_delta = self._view(self._rewards_view)
        sim_done = self._view(self._dones_view)
        self._score_difference = self._view(self._transition_score_diff_view)
        self._episode_ticks = self._view(self._transition_episode_ticks_view)
        self._overtime = self._view(self._transition_overtime_view)

        sim_terminated = sim_done & score_delta.ne(0)
        sim_truncated = sim_done & ~sim_terminated

        self._events = CarlEvents.from_native(
            self._env.events,
            score_delta = score_delta,
            done        = sim_done,
            terminated  = sim_terminated,
            truncated   = sim_truncated,
        )

        exercise = None

        if self.termination_manager is not None:
            transition_state = None

            if self.termination_manager.runtime.pack.needs_state:
                transition_state = CarlState.from_raw(
                    self._tensor(self._env.get_transition_state(), copy=False),
                    self.n_cars,
                    self._boost_pad_positions,
                    self._team_sign,
                )

            exercise = self.termination_manager.step(
                self._events, self._env.frameskip, state=transition_state,
            )
            exercise_terminated = exercise.succeeded | exercise.failed
            sim_terminated = sim_terminated | exercise_terminated
            sim_truncated = (sim_truncated | exercise.timed_out) & ~sim_terminated
            exercise_done = exercise_terminated | exercise.timed_out
            self._events.done = sim_terminated | sim_truncated
            self._events.terminated = sim_terminated
            self._events.truncated = sim_truncated

        if self.reward_funcs:
            reward, reward_info = self._custom_reward(actions)
        else:
            reward = (score_delta[:, None] * self._team_sign).reshape(self.n_envs)
            reward_info = {}

        needs_obs_sync = False
        if exercise is not None:
            self._env.reset_selected((exercise_done & ~sim_done).contiguous())
            needs_obs_sync = True

        reset_mask = sim_terminated | sim_truncated
        if self._apply_reset_state(reset_mask):
            needs_obs_sync = True

        if self.termination_manager is not None:
            self.termination_manager.reset(reset_mask)

        self._clear_sim_stats(reset_mask)
        obs = self._observe(sync=needs_obs_sync)

        terminated = self._per_car(sim_terminated)
        truncated = self._per_car(sim_truncated)
        done = terminated | truncated

        if self.defer_episode_reporting:
            if self._track_episode_reports:
                self._episode_return += reward
                self._episode_length += 1
                self._episode_reports.append((
                    self._episode_return.clone(), self._episode_length.clone(), done.clone(),
                ))
                self._episode_return.masked_fill_(done, 0)
                self._episode_length.masked_fill_(done, 0)

            info = {
                **reward_info,
                "final_obs": CARLObservation.from_tensor(
                    self._view(self._transition_obs_view).view(
                        self.n_envs, self._env.obs_dim,
                    ),
                    self.n_cars,
                ),
                "_final_obs": done,
            }
            return obs, reward, terminated, truncated, info

        self._episode_return += reward
        self._episode_length += 1

        finished = done.nonzero(as_tuple=True)[0]
        info: dict[str, Any] = {"reward": [], "length": []}

        if finished.numel():
            info = {
                "reward":     self._episode_return[finished].cpu().tolist(),
                "length":     self._episode_length[finished].cpu().tolist(),
                "final_obs":  CARLObservation.from_tensor(
                    self._view(self._transition_obs_view).view(
                        self.n_envs, self._env.obs_dim
                    ),
                    self.n_cars,
                ),
                "_final_obs": done,
                **reward_info,
            }
            self._episode_return[finished] = 0
            self._episode_length[finished] = 0

        if exercise is not None:
            info["exercise_success"] = exercise.succeeded
            info["exercise_failure"] = exercise.failed
            info["exercise_timeout"] = exercise.timed_out

        return obs, reward, terminated, truncated, info

    def drain_episode_reports(self) -> dict[str, list[Any]]:
        """Transfer completed episodes at a rollout boundary, in step/actor order.

        Every completion is retained, including repeated episodes for one actor.
        Explicit reset discards pending reports along with the episode counters.
        """
        self._check_open()
        if not self._episode_reports:
            return {"reward": [], "length": []}

        returns, lengths, dones = zip(*self._episode_reports)
        finished = th.stack(dones).flatten().nonzero(as_tuple=True)[0]
        reports = {
            "reward": th.stack(returns).flatten()[finished].cpu().tolist(),
            "length": th.stack(lengths).flatten()[finished].cpu().tolist(),
        }
        self._episode_reports.clear()
        return reports

    def render(self) -> None:
        return None

    def close(self, **_: Any) -> None:
        if self.closed:
            return
        self._sync()
        self._obs_view = None
        self._transition_obs_view = None
        self._rewards_view = None
        self._dones_view = None
        self._transition_score_diff_view = None
        self._transition_episode_ticks_view = None
        self._transition_overtime_view = None
        self._transition_car_touches_view = None
        del self._env
        self._events = None
        self.closed = True
