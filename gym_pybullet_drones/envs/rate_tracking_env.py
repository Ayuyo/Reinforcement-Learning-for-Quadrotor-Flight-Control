import numpy as np
from gymnasium import spaces

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics


# ---------------------------------------------------------------------------
# State vector layout — from BaseAviary._getDroneStateVector() / _computeObs()
#   [0:3]   pos        (x, y, z)
#   [3:7]   quaternion (qx, qy, qz, qw)
#   [7:10]  rpy        (roll, pitch, yaw)
#   [10:13] vel        (vx, vy, vz)
#   [13:16] ang_v      (wx, wy, wz)
#   [16:20] last RPMs  (p0, p1, p2, p3)
# _computeObs() returns shape (NUM_DRONES, 20); we always use drone 0 → row [0]
# ---------------------------------------------------------------------------
_POS  = slice(0,  3)
_RPY  = slice(7,  10)
_ANGV = slice(13, 16)

AXIS_TO_IDX = {"wx": 0, "wy": 1, "wz": 2}

# Spawn height (m). High enough to survive random actions from an untrained
# policy without immediately hitting the ground. Passed via initial_xyzs so
# BaseAviary._housekeeping() uses it on every reset() call.
SPAWN_Z = 1.0


class RateTrackingEnv(CtrlAviary):
    """
    Gymnasium environment for PPO angular-rate inner-loop tracking.

    API notes (from BaseAviary source)
    -----------------------------------
    - super().__init__() accepts initial_xyzs as a (NUM_DRONES, 3) array.
      This is stored as self.INIT_XYZS and re-used on every reset() via
      _housekeeping(), so setting it in __init__ is all that is needed to
      control spawn height permanently.

    - super().step(action) expects action shape (NUM_DRONES, 4) in raw RPM.
      It passes through _preprocessAction() which simply clips to [0, MAX_RPM].
      It returns (obs, reward, terminated, truncated, info) where reward /
      terminated / truncated come from _computeReward() / _computeTerminated() /
      _computeTruncated() — all of which CtrlAviary returns as dummies (-1 /
      False / False). We override these three methods here.

    - super().reset() calls _housekeeping() then _computeObs(), so the
      returned obs is already a fresh (1, 20) array at INIT_XYZS position.

    - _computeObs() returns shape (NUM_DRONES, 20). Always index [0] for
      the single drone.

    Design
    -------
    Action   : 4D in [-1, 1], mapped to RPM = HOVER_RPM + SCALE * HOVER_RPM * a
               SCALE = 0.20 gives enough torque for ~1.5 rad/s commands.
               During the 2 s warm-up the action is linearly annealed from
               5 % → 100 % of its magnitude so the untrained policy cannot
               immediately flip the drone.

    Obs (12D): [wx, wy, wz, cmd_wx, cmd_wy, cmd_wz, roll, pitch, prev_a(4)]

    Reward   : tracking (dominant) + altitude + attitude + smoothness + crash

    Terminate: only on unrecoverable physical states (crash / flip / OOB).
               Episode length is handled by truncation only.
    """

    # ------------------------------------------------------------------
    # Constants
    # ------------------------------------------------------------------
    STEP_TIME_SEC = 2.0    # warm-up before rate command fires
    # ACTION_SCALE  = 0.20   # fraction of HOVER_RPM per motor
    ACTION_SCALE = 0.08
    MAX_RATE_CMD  = 1.5    # rad/s
    MAX_TILT_DEG  = 75.0
    MAX_XY_M      = 4.0
    MAX_Z_M       = 4.0
    MIN_Z_M       = 0.05   # slightly above ground; contact physics are noisy
    CRASH_PENALTY = -50.0

    def __init__(
        self,
        drone_model     : DroneModel = DroneModel.CF2X,
        physics         : Physics    = Physics.PYB,
        pyb_freq        : int   = 240,
        ctrl_freq       : int   = 48,
        gui             : bool  = False,
        record          : bool  = False,
        episode_len_sec : float = 10.0,
        command_mode    : str   = "random_single_axis",
        fixed_axis      : str   = "wx",
        fixed_cmd       : float = 1.0,
    ):
        self._episode_len_sec = float(episode_len_sec)
        self._command_mode    = command_mode
        self._fixed_axis      = fixed_axis
        self._fixed_cmd       = float(fixed_cmd)

        # Initialise before super() in case any parent method calls step/reset
        self._step_count   = 0
        self._target_rates = np.zeros(3, dtype=np.float32)
        self._prev_action  = np.zeros(4, dtype=np.float32)
        self._prev_ang_v = np.zeros(3, dtype=np.float32)

        # Pass spawn height via initial_xyzs — BaseAviary stores this as
        # INIT_XYZS and uses it on every _housekeeping() / reset() call.
        initial_xyzs = np.array([[0.0, 0.0, SPAWN_Z]])

        super().__init__(
            drone_model          = drone_model,
            num_drones           = 1,
            neighbourhood_radius = np.inf,
            initial_xyzs         = initial_xyzs,
            initial_rpys         = np.zeros((1, 3)),
            physics              = physics,
            pyb_freq             = pyb_freq,
            ctrl_freq            = ctrl_freq,
            gui                  = gui,
            record               = record,
            obstacles            = False,
            user_debug_gui       = False,
        )

        self._rpm_scale   = self.ACTION_SCALE * self.HOVER_RPM
        self._max_steps   = int(episode_len_sec * self.CTRL_FREQ)
        self._step_switch = int(self.STEP_TIME_SEC * self.CTRL_FREQ)

        # Override spaces
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        obs_hi = np.array(
            [np.inf] * 3 +  # ang_v
            [np.inf] * 3 +  # cmd
            [np.inf] * 3 +  # error
            [np.pi, np.pi] +  # roll, pitch
            [np.inf] +  # z
            [np.inf] +  # vz
            [1.0] * 4,  # prev action
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-obs_hi, high=obs_hi, dtype=np.float32
        )

    # -----------------------------------------------------------------------
    # Gymnasium API
    # -----------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        # super().reset() calls _housekeeping() which reloads the drone at
        # INIT_XYZS = [[0, 0, SPAWN_Z]], then calls _computeObs()
        raw_obs, info = super().reset(seed=seed, options=options)

        self._step_count   = 0
        self._prev_action  = np.zeros(4, dtype=np.float32)
        self._prev_ang_v = np.zeros(3, dtype=np.float32)
        self._target_rates = self._sample_command()

        return self._build_obs(raw_obs), info

    def step(self, action: np.ndarray):
        action = np.clip(
            np.asarray(action, dtype=np.float32).reshape(4,), -1.0, 1.0
        )

        # Anneal action magnitude during warm-up: start at 5 %, ramp to 100 %
        # by step_switch. Prevents untrained policy from immediately flipping.
        if self._step_count < self._step_switch:
            scale = 0.05 + 0.95 * (self._step_count / self._step_switch)
            effective = action * scale
        else:
            effective = action

        # BaseAviary._preprocessAction expects (NUM_DRONES, 4) raw RPM
        rpm = np.clip(
            self.HOVER_RPM + self._rpm_scale * effective,
            0.0, self.MAX_RPM
        ).reshape(1, 4).astype(np.float32)

        raw_obs, _, _, _, info = super().step(rpm)

        self._step_count += 1

        terminated = self._computeTerminated()
        truncated  = self._computeTruncated()
        reward = self._computeReward(action, terminated)

        state_now = self._state()
        self._prev_ang_v = state_now[_ANGV].copy()
        self._prev_action = action.copy()

        return self._build_obs(raw_obs), reward, terminated, truncated, info

    # -----------------------------------------------------------------------
    # CtrlAviary abstract overrides
    # (BaseAviary.step() calls these; names must match exactly)
    # -----------------------------------------------------------------------

    def _computeReward(self, action=None, terminated=False):
        """Called by BaseAviary.step() with no args; also called by our step()
        with (action, terminated). Guard with defaults so both work."""
        if action is None:
            return -1  # dummy for BaseAviary internal call

        state = self._state()
        ang_v = state[_ANGV]
        rpy   = state[_RPY]
        pos   = state[_POS]
        cmd   = self._current_command()

        err = ang_v - cmd

        if self._step_count < self._step_switch:
            tracking_w = 0.5
        else:
            tracking_w = 2.0

        tracking = -tracking_w * float(np.dot(err, err))

        z_w = 1.0 if self._step_count <= self._step_switch else 0.2
        altitude = -z_w * float((pos[2] - SPAWN_Z) ** 2)

        attitude = -0.1 * float(rpy[0] ** 2 + rpy[1] ** 2)

        delta = action - self._prev_action
        smoothness = -0.05 * float(np.dot(delta, delta))
        effort = -0.001 * float(np.dot(action, action))

        ang_acc = ang_v - self._prev_ang_v
        ang_acc_penalty = -0.02 * float(np.dot(ang_acc, ang_acc))

        crash = self.CRASH_PENALTY if terminated else 0.0

        return tracking + altitude + attitude + smoothness + ang_acc_penalty + effort + crash

    def _computeTerminated(self):
        state    = self._state()
        pos      = state[_POS]
        rpy      = state[_RPY]
        max_tilt = np.deg2rad(self.MAX_TILT_DEG)

        crashed = pos[2] < self.MIN_Z_M
        oob     = (abs(pos[0]) > self.MAX_XY_M or
                   abs(pos[1]) > self.MAX_XY_M or
                   pos[2] > self.MAX_Z_M)
        flipped = abs(rpy[0]) > max_tilt or abs(rpy[1]) > max_tilt

        return bool(crashed or oob or flipped)

    def _computeTruncated(self):
        return self._step_count >= self._max_steps

    def _computeInfo(self):
        return {"step": self._step_count, "cmd": self._current_command().tolist()}

    # -----------------------------------------------------------------------
    # Command schedule
    # -----------------------------------------------------------------------

    def _sample_command(self) -> np.ndarray:
        cmd = np.zeros(3, dtype=np.float32)

        if self._command_mode == "single_axis_step":
            cmd[AXIS_TO_IDX[self._fixed_axis]] = self._fixed_cmd
            return cmd

        if self._command_mode == "random_single_axis":
            idx  = np.random.randint(0, 3)
            mag  = np.random.uniform(0.3, self.MAX_RATE_CMD)
            sign = np.random.choice([-1.0, 1.0])
            cmd[idx] = float(sign * mag)
            return cmd

        if self._command_mode == "random_vector":
            return np.random.uniform(
                -self.MAX_RATE_CMD, self.MAX_RATE_CMD, size=3
            ).astype(np.float32)

        raise ValueError(f"Unknown command_mode: '{self._command_mode}'")

    def _current_command(self) -> np.ndarray:
        """Zero during warm-up, then target. Called by evaluate_ppo_rate.py."""
        if self._step_count < self._step_switch:
            return np.zeros(3, dtype=np.float32)
        return self._target_rates.copy()

    # -----------------------------------------------------------------------
    # Observation
    # -----------------------------------------------------------------------

    def _build_obs(self, raw_obs) -> np.ndarray:
        state = np.asarray(raw_obs, dtype=np.float32)
        if state.ndim == 2:
            state = state[0]

        cmd = self._current_command()
        ang_v = state[_ANGV]
        err = ang_v - cmd
        z = state[2:3]
        vz = state[12:13]

        return np.concatenate([
            ang_v,
            cmd,
            err,
            state[_RPY][:2],
            z,
            vz,
            self._prev_action,
        ]).astype(np.float32)

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _state(self) -> np.ndarray:
        """Return the current flat (20,) drone state vector."""
        return self._getDroneStateVector(0)
