import math

import numpy as np
import torch
from src.Game import Game
from src.Game.bird import Bird
from src.Game.game_object import GameObject
from src.Game.pipe import Pipe
from src.Game.timer import Timer
from src.common.consts import neurons_per_group

PIPE_CLEAR_REWARD = 10.0
COLLISION_PENALTY = 5.0
SURVIVAL_REWARD = 0.02
GAP_ALIGNMENT_REWARD = 0.5
GAP_CENTER_TOLERANCE = (Pipe.PIPE_OPENING_SIZE - Bird.BIRD_SIZE[1]) / 2.0
GAP_ALIGNMENT_SIGMA = GAP_CENTER_TOLERANCE / 2.0
BASELINE_GF_SPIKES = 20.36  # Mean from the initial training run's episode 0.
BRAIN_STEPS_PER_FRAME = 16


def neutral_jump_probability() -> float:
    """Return the per-frame jump probability with zero expected vertical drift.

    A jump resets vertical speed to ``-JUMP_BOOST_SCREENS_PER_SECOND``;
    it is not an additive impulse. Account for that reset, gravity applied once
    per frame, and the jump cooldown. The interval between accepted jumps is
    ``cooldown - 1`` turns plus a geometric wait for the next sampled jump.
    """
    dt = 1.0 / Timer.TURNS_PER_SECOND
    gravity_per_turn = float(GameObject.GRAVITY[1]) * dt
    upward_speed = Bird.JUMP_BOOST_SCREENS_PER_SECOND
    cooldown_turns = int(Bird.JUMP_TIMEOUT_TURNS)
    cooldown_offset = max(cooldown_turns - 1, 0)

    def expected_cycle_displacement(probability: float) -> float:
        expected_wait = 1.0 / probability
        expected_turns = cooldown_offset + expected_wait
        expected_turns_product = (
            cooldown_offset * (cooldown_offset + 1)
            + 2 * cooldown_offset * expected_wait
            + 2 * expected_wait**2
        )
        return dt * (
            -upward_speed * expected_turns
            + 0.5 * gravity_per_turn * expected_turns_product
        )

    low, high = 1e-6, 1.0
    for _ in range(80):
        midpoint = (low + high) / 2.0
        if expected_cycle_displacement(midpoint) > 0:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def neutral_accepted_flaps_per_frame() -> float:
    """Expected cooldown-accepted jumps per frame at the neutral policy rate."""
    probability = neutral_jump_probability()
    cooldown_offset = max(int(Bird.JUMP_TIMEOUT_TURNS) - 1, 0)
    return 1.0 / (cooldown_offset + 1.0 / probability)


def _gap_alignment_reward(opening_height_distance: float) -> float:
    """Gaussian reward for keeping the bird near the opening's vertical center."""
    normalized_error = opening_height_distance / GAP_ALIGNMENT_SIGMA
    return math.exp(-0.5 * normalized_error**2)


def encode_distances_to_current(
    distances: np.ndarray,
    num_vars: int = 4,
    neurons_per_var: int = neurons_per_group,
) -> torch.Tensor:
    """
    Encodes physical distance observations into population currents using Gaussian receptive fields.
    Each variable has its own native physical range:
      - Variable 0 (floor_distance): [0.0, 1.0]
      - Variable 1 (ceiling_distance): [0.0, 1.0]
      - Variable 2 (next_pipe_distance): [0.0, 1.0]
      - Variable 3 (pipe_opening_height_difference): [-1.0, 1.0]
    """
    is_unbatched = distances.ndim == 1
    dists = distances.copy()
    if is_unbatched:
        dists = np.expand_dims(dists, axis=0)

    batch_size = dists.shape[0]
    currents = np.zeros((batch_size, num_vars * neurons_per_var), dtype=np.float32)

    # Native physical bounds for each observation feature
    variable_bounds = [
        (0.0, 1.0),   # floor_distance
        (0.0, 1.0),   # ceiling_distance
        (0.0, 1.0),   # next_pipe_distance
        (-1.0, 1.0),  # pipe_opening_height_difference
    ]

    for i in range(num_vars):
        v_min, v_max = variable_bounds[i]
        centers = np.linspace(v_min, v_max, neurons_per_var)
        sigma = (v_max - v_min) / neurons_per_var

        dist_val = dists[:, i : i + 1]
        var_currents = np.exp(-((dist_val - centers) ** 2) / (2 * (sigma**2)))

        start_idx = i * neurons_per_var
        end_idx = start_idx + neurons_per_var
        currents[:, start_idx:end_idx] = var_currents

    tensor_currents = torch.tensor(currents, dtype=torch.float32)
    if is_unbatched:
        return tensor_currents.squeeze(0)
    return tensor_currents


def gf_spikes_to_jump_probability(
    total_gf_spikes: torch.Tensor,
    steps_per_frame: int = BRAIN_STEPS_PER_FRAME,
) -> torch.Tensor:
    """Map Giant Fiber activity linearly to a physics-calibrated jump rate.

    The baseline firing count comes from the initial run. A linear map makes
    the mean probability track the mean spike count directly; a sigmoid here
    would inflate the mean probability when spike counts vary across frames.
    """
    baseline_spikes = BASELINE_GF_SPIKES * steps_per_frame / 16.0
    baseline_probability = neutral_jump_probability()
    probabilities = total_gf_spikes * (baseline_probability / baseline_spikes)
    return probabilities.clamp(min=0.0, max=1.0)


def gf_spikes_to_jump_distribution(
    total_gf_spikes: torch.Tensor,
    steps_per_frame: int = BRAIN_STEPS_PER_FRAME,
) -> torch.distributions.Bernoulli:
    """Build the shared stochastic jump policy used in training and playback."""
    probabilities = gf_spikes_to_jump_probability(total_gf_spikes, steps_per_frame)
    return torch.distributions.Bernoulli(probs=probabilities)


class GameWrapperObject:
    """
    Single-instance RL wrapper around a Game object.
    Responsible for stepping the game, computing shaped rewards, and tracking state.
    """
    def __init__(self, seed: int | None = None):
        self._game = Game(seed=seed)
        self._score = 0

    @property
    def game(self) -> Game:
        return self._game

    @property
    def alive(self) -> bool:
        return self._game.alive

    @property
    def score(self) -> int:
        return self._game.score

    @property
    def can_jump(self) -> bool:
        return self._game.bird.jump_ready

    def reset(self) -> np.ndarray:
        obs = self._game.reset()
        self._score = 0
        return obs.as_array()

    def get_input_currents(self) -> torch.Tensor:
        obs = self._game.observe()
        return encode_distances_to_current(obs.as_array())

    def step(self, should_jump: bool) -> tuple[np.ndarray, float, bool]:
        """
        Executes an action, returning:
          - observation_array: np.ndarray of shape (4,)
          - reward: shaped reward scalar
          - done: boolean indicating if game has terminated
        """
        obs = self._game.step(should_jump)
        done = not self._game.alive

        # Reward survival and staying near the upcoming gap on every frame. A
        # potential-difference reward would telescope and provide no ongoing
        # learning signal for intermediate decisions.
        cleared_pipes = self._game.score - self._score
        reward = 0.0 if done else SURVIVAL_REWARD
        reward += cleared_pipes * PIPE_CLEAR_REWARD
        self._score = self._game.score

        if not done:
            reward += GAP_ALIGNMENT_REWARD * _gap_alignment_reward(
                obs.opening_height_distance
            )

        if done:
            reward -= COLLISION_PENALTY

        return obs.as_array(), reward, done


class SynchronizedBatchedGames:
    """
    Synchronous vectorized batch of Flappy Bird environments.
    Composed of individual GameWrapperObject instances to avoid logic duplication.
    """
    def __init__(self, batch_size: int = 32):
        self.batch_size = batch_size
        self.games = [GameWrapperObject() for _ in range(batch_size)]
        self.active = [True] * batch_size

    @property
    def scores(self) -> list[int]:
        return [g.score for g in self.games]

    @property
    def jump_ready(self) -> list[bool]:
        return [active and game.can_jump for active, game in zip(self.active, self.games)]

    def reset(self) -> np.ndarray:
        self.active = [True] * self.batch_size
        states = [g.reset() for g in self.games]
        return np.array(states)

    def step(self, actions: list[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """
        actions: list or array of integers [0 or 1] of length batch_size
        """
        next_states = np.zeros((self.batch_size, 4))
        rewards = np.zeros(self.batch_size)

        for i, game in enumerate(self.games):
            if self.active[i]:
                state, reward, done = game.step(bool(actions[i]))
                next_states[i] = state
                rewards[i] = reward

                if done:
                    self.active[i] = False
            else:
                next_states[i] = [0.0, 0.0, 0.0, 0.0]
                rewards[i] = 0.0

        return next_states, rewards, not any(self.active)
