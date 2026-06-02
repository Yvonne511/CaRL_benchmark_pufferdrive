"""
PufferDriveAgent – runs a PufferDrive4 (NuPlan-trained) policy inside the
CaRL/CARLA evaluation pipeline.

The agent adapts CARLA world state to PufferDrive4's flat 1295-d observation,
runs the Drive policy, and converts discrete jerk actions back to
carla.VehicleControl via a simple kinematic bicycle model.

Configuration
─────────────
Place a puffer_config.yaml file in the directory you pass to path_to_conf_file:

    puffer_repo_dir: /scratch/yw4142/PufferDrive4   # repo root (added to sys.path)
    experiment_dir:  /scratch/yw4142/experiments/puffer_drive_abc123
    # Optional – auto-discovers latest *.pt in experiment_dir/models/ if omitted
    model_path:  models/model_puffer_drive_000100.pt  # relative OR absolute
    # Optional
    device: cuda   # or cpu

The agent reads policy architecture from experiment_dir/config.yaml (saved
automatically by pufferl.train).

Leaderboard entry point:  PufferDriveAgent
"""

import glob
import math
import os
import subprocess
import sys
import types
from datetime import datetime

import carla
import numpy as np
import torch
import yaml

from leaderboard.autoagents import autonomous_agent
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from birds_eye_view.run_stop_sign import RunStopSign
from nav_planner import RoutePlanner
from puffer_drive_obs import PufferDriveObsAdapter
import rl_utils as rl_u


def get_entry_point():
    return 'PufferDriveAgent'


# ─── Jerk-dynamics action constants (mirror drive.h) ─────────────────────────
_JERK_LONG = [-15.0, -4.0, 0.0, 4.0]   # m/s³, 4 values
_JERK_LAT  = [-4.0,  0.0,  4.0]         # m/s³, 3 values
# Classic-dynamics action constants
_ACCEL_V   = [-4.0, -2.667, -1.333, 0.0, 1.333, 2.667, 4.0]  # m/s²
_STEER_V   = [-0.667, -0.5, -0.333, -0.167, 0.0, 0.167, 0.333, 0.5, 0.667]  # rad

_MAX_ACCEL     = 4.0            # m/s²   (throttle ceiling)
_MAX_DECEL     = 10.0           # m/s²   (brake ceiling)
_WHEELBASE     = 2.7            # m      (typical CARLA vehicle)
_MAX_STEER_RAD = math.radians(70.0)
_DT            = 0.1            # s      (10 Hz)


# ─── Lightweight mock of the Drive env API ───────────────────────────────────

class _MockDriveEnv:
    """
    Provides the subset of Drive.__init__ attributes that come from the env.
    Built from the config.yaml that pufferl.train() saves next to models/.

    The single_action_space uses pufferlib.spaces so that Drive.__init__'s
    isinstance(env.single_action_space, pufferlib.spaces.Box) check works.
    pufferlib must already be importable (sys.path has been extended).
    """

    def __init__(self, cfg):
        env = cfg.get('env', {})

        def _s(v, default=''):
            """Strip wrapping quotes inserted by the ini → yaml round-trip."""
            return str(v).strip('"').strip("'") if v is not None else default

        dyn   = _s(env.get('dynamics_model', 'jerk'))
        atype = _s(env.get('action_type',    'discrete'))

        self.ego_features = 10 if dyn == 'jerk' else 8

        lane_n     = int(env.get('obs_slots_lane_n',             80))
        boundary_n = int(env.get('obs_slots_boundary_n',         80))
        dropout_lane     = float(env.get('obs_dropout_lane',     0.0))
        dropout_boundary = float(env.get('obs_dropout_boundary', 0.0))

        self.obs_slots_lane_n             = lane_n
        self.obs_slots_boundary_n         = boundary_n
        self.obs_slots_partners_n         = int(env.get('obs_slots_partners_n',          16))
        self.obs_slots_traffic_controls_n = int(env.get('obs_slots_traffic_controls_n',   4))

        def _kept(n, dropout):
            return max(0, int(n * (1.0 - min(max(dropout, 0.0), 1.0))))

        self.obs_slots_lane_kept     = _kept(lane_n,     dropout_lane)
        self.obs_slots_boundary_kept = _kept(boundary_n, dropout_boundary)

        self.partner_features         = 8
        self.road_features            = 7
        self.traffic_control_features = 7

        rw_cond = str(env.get('reward_conditioning', 'False')).lower() == 'true'
        self.num_reward_coefs = 17 if rw_cond else 0

        ttype   = _s(env.get('target_type', 'static'))
        n_goals = int(env.get('num_target_waypoints', 3))
        self.target_dim = n_goals * (5 if ttype == 'dynamic' else 3)

        # Action space – use pufferlib.spaces so isinstance checks pass
        import pufferlib.spaces as _ps
        if atype == 'continuous':
            self.single_action_space = _ps.Box(-1.0, 1.0, (2,), dtype=np.float32)
        elif dyn == 'jerk':
            self.single_action_space = _ps.MultiDiscrete(
                [len(_JERK_LONG) * len(_JERK_LAT)])
        else:
            self.single_action_space = _ps.MultiDiscrete(
                [len(_ACCEL_V) * len(_STEER_V)])

        self._dyn   = dyn
        self._atype = atype


# ─── Main agent ──────────────────────────────────────────────────────────────

class PufferDriveAgent(autonomous_agent.AutonomousAgent):

    # ── Leaderboard lifecycle ─────────────────────────────────────────────────

    def setup(self, path_to_conf_file, route_index=None):
        self.step        = -1
        self.track       = autonomous_agent.Track.MAP
        self.initialized = False
        self.list_traffic_lights = []
        self._last_control = carla.VehicleControl(steer=0.0, throttle=0.0, brake=1.0)

        # ── Load agent config ─────────────────────────────────────────────
        pconf_path = os.path.join(path_to_conf_file, 'puffer_config.yaml')
        with open(pconf_path) as fh:
            pconf = yaml.safe_load(fh)

        puffer_repo = pconf['puffer_repo_dir']
        if puffer_repo not in sys.path:
            sys.path.insert(0, puffer_repo)

        # ── Resolve experiment dir and model path ─────────────────────────
        exp_dir    = pconf.get('experiment_dir', path_to_conf_file)
        model_path = pconf.get('model_path', None)
        if model_path and not os.path.isabs(model_path):
            model_path = os.path.join(exp_dir, model_path)
        if not model_path:
            for pat in [
                os.path.join(exp_dir, 'models', 'model_puffer_drive_*.pt'),
                os.path.join(exp_dir, 'models', '*.pt'),
                os.path.join(exp_dir, '*.pt'),
            ]:
                candidates = sorted(glob.glob(pat))
                if candidates:
                    model_path = candidates[-1]   # latest (zero-padded epoch)
                    break
        if not model_path:
            raise FileNotFoundError(
                f'[PufferDriveAgent] No .pt model found under {exp_dir}')
        print(f'[PufferDriveAgent] model: {model_path}')

        # ── Load training config.yaml ─────────────────────────────────────
        for cfg_candidate in [
            os.path.join(exp_dir, 'config.yaml'),
            os.path.join(os.path.dirname(os.path.dirname(model_path)), 'config.yaml'),
        ]:
            if os.path.exists(cfg_candidate):
                with open(cfg_candidate) as fh:
                    train_cfg = yaml.safe_load(fh) or {}
                print(f'[PufferDriveAgent] config: {cfg_candidate}')
                break
        else:
            train_cfg = {}
            print('[PufferDriveAgent] WARNING: no config.yaml found; using defaults')

        # ── Build mock env and instantiate Drive policy ───────────────────
        env_mock = _MockDriveEnv(train_cfg)

        from pufferlib.ocean.torch import Drive
        pol_cfg = train_cfg.get('policy', {})

        def _i(k, default): return int(pol_cfg.get(k, default))
        def _f(k, default): return float(pol_cfg.get(k, default))
        def _b(k, default): return str(pol_cfg.get(k, default)).lower() not in ('false', '0', 'none')

        self.policy = Drive(
            env                  = env_mock,
            input_size           = _i('input_size',           64),
            backbone_hidden_size = _i('backbone_hidden_size', 512),
            backbone_num_layers  = _i('backbone_num_layers',    4),
            actor_hidden_size    = _i('actor_hidden_size',    512),
            actor_num_layers     = _i('actor_num_layers',       0),
            critic_hidden_size   = _i('critic_hidden_size',   512),
            critic_num_layers    = _i('critic_num_layers',      0),
            encoder_gigaflow     = _b('encoder_gigaflow',    True),
            dropout              = _f('dropout',              0.0),
            split_network        = _b('split_network',       False),
        )

        device_str = pconf.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device(device_str)

        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        # Strip DDP / torch.compile prefixes if present
        cleaned = {}
        for k, v in state_dict.items():
            while k.startswith(('module.', '_orig_mod.')):
                k = k.split('.', 1)[1]
            cleaned[k] = v
        self.policy.load_state_dict(cleaned, strict=True)
        self.policy.to(self.device)
        self.policy.eval()

        self._dyn   = env_mock._dyn    # 'jerk' | 'classic'
        self._atype = env_mock._atype  # 'discrete' | 'continuous'

        # Jerk integration state (reset in agent_init)
        self._a_long = 0.0
        self._a_lat  = 0.0

        # CARLA config needed for action repeat
        self._action_repeat = int(pconf.get('action_repeat', 1))

        self._train_cfg = train_cfg   # needed by obs adapter in agent_init

        # ── Recording ─────────────────────────────────────────────────────
        self._record       = int(os.environ.get('RECORD', 0)) == 1
        self._save_path    = os.environ.get('SAVE_PATH', None)
        self._ffmpeg_proc  = None
        self._video_path   = None
        self._video_tag    = None   # set per-route in agent_init

        print(f'[PufferDriveAgent] ready  dyn={self._dyn}  atype={self._atype}'
              f'  device={device_str}  record={self._record}')

    # Rear-chase camera: 1.5 m behind, 2.5 m up, slight down-tilt.
    # radius = sqrt(1.5²+2.5²) ≈ 2.92 m  (leaderboard limit: 3.0 m)
    # Set RECORD_VIEW=top for a top-down view at z=2.9 m (footprint ≈ 8 m).
    _CAM_ID = 'record_cam'

    def sensors(self):
        if not self._record:
            return []
        view = os.environ.get('RECORD_VIEW', 'chase').lower()
        if view == 'top':
            return [{
                'type':  'sensor.camera.rgb',
                'id':    self._CAM_ID,
                'x': 0.0, 'y': 0.0, 'z': 2.9,
                'roll': 0.0, 'pitch': -90.0, 'yaw': 0.0,
                'width': 512, 'height': 512,
                'fov': 110,
            }]
        # default: rear-chase
        return [{
            'type':  'sensor.camera.rgb',
            'id':    self._CAM_ID,
            'x': -1.5, 'y': 0.0, 'z': 2.5,
            'roll': 0.0, 'pitch': -15.0, 'yaw': 0.0,
            'width': 800, 'height': 450,
            'fov': 100,
        }]

    # ── Per-route init ────────────────────────────────────────────────────────

    def agent_init(self):
        self.vehicle      = CarlaDataProvider.get_hero_actor()
        self.world        = self.vehicle.get_world()
        self.world_map    = CarlaDataProvider.get_map()
        self.stop_sign_criteria = RunStopSign(self.world, self.world_map)
        self.vehicles_all = []
        self.walkers_all  = []
        self.list_traffic_lights = []

        for actor in self.world.get_actors().filter('*traffic_light*'):
            center, wps = rl_u.get_traffic_light_waypoints(actor, self.world_map)
            self.list_traffic_lights.append((actor, center, wps))

        self.route_planner = RoutePlanner()
        self.route_planner.set_route(self.dense_global_plan_world_coord)

        self.obs_adapter = PufferDriveObsAdapter.from_config(
            self.vehicle, self.world_map,
            self.list_traffic_lights, self.stop_sign_criteria,
            self._train_cfg,
        )
        self.obs_adapter.reset()
        self._a_long = 0.0
        self._a_lat  = 0.0

        if self._record:
            self._ffmpeg_proc = None
            self._video_path  = None
            self._video_tag   = datetime.now().strftime('%Y%m%d_%H%M%S')

        self.initialized = True

    # ── Step ──────────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def run_step(self, input_data, timestamp, sensors=None):
        self.step += 1

        if not self.initialized:
            self.agent_init()
            return self._last_control

        if self.step % self._action_repeat != 0:
            return self._last_control

        # Refresh actor lists and stop signs
        actors = self.world.get_actors()
        self.vehicles_all = actors.filter('*vehicle*')
        self.walkers_all  = actors.filter('*walker*')
        self.stop_sign_criteria.tick(self.vehicle)

        # Current route ahead
        pos = self.vehicle.get_transform().location
        waypoint_route = self.route_planner.run_step(np.array([pos.x, pos.y]))

        # Build observation
        obs_np = self.obs_adapter.get_observation(
            waypoint_route, self.vehicles_all, self.walkers_all, timestamp)
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32,
                                 device=self.device).unsqueeze(0)

        # Policy forward (state=None for MLP; LSTMWrapper handled separately)
        logits, _ = self.policy.forward_eval(obs_t, None)

        # Decode and convert to CARLA control
        control = self._logits_to_control(logits)
        self._last_control = control

        # Pipe frame to ffmpeg if recording
        if self._record and self._CAM_ID in input_data:
            # input_data[id] = (timestamp, ndarray H×W×4 BGRA)
            bgr = input_data[self._CAM_ID][1][:, :, :3]
            if self._ffmpeg_proc is None:
                self._ffmpeg_proc, self._video_path = self._open_ffmpeg(bgr)
            self._ffmpeg_proc.stdin.write(bgr.tobytes())

        return control

    def _open_ffmpeg(self, first_frame):
        h, w  = first_frame.shape[:2]
        os.makedirs(self._save_path, exist_ok=True)
        tag   = self._video_tag or datetime.now().strftime('%Y%m%d_%H%M%S')
        path  = os.path.join(self._save_path, f'puffer_drive_{tag}.mp4')
        cmd   = [
            'ffmpeg', '-y',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', f'{w}x{h}', '-pix_fmt', 'bgr24', '-r', '10',
            '-i', '-',
            '-vcodec', 'libx264', '-crf', '23', '-pix_fmt', 'yuv420p',
            path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return proc, path

    def destroy(self, results=None):
        if self._ffmpeg_proc is not None:
            self._ffmpeg_proc.stdin.close()
            self._ffmpeg_proc.wait()
            print(f'[PufferDriveAgent] video → {self._video_path}')
            self._ffmpeg_proc = None

    # ── Action decoding ───────────────────────────────────────────────────────

    def _logits_to_control(self, logits):
        """Map policy logits → carla.VehicleControl (greedy / argmax)."""
        if self._atype == 'continuous':
            # logits is a Normal distribution; use the mean for eval
            loc = logits.loc if hasattr(logits, 'loc') else logits[0]
            arr = loc.squeeze(0).cpu().numpy()
            a_long = float(np.clip(arr[0], -1.0, 1.0)) * _MAX_ACCEL
            a_lat  = float(np.clip(arr[1], -1.0, 1.0)) * 4.0
            return self._accel_to_control(a_long, a_lat)

        # Discrete
        if isinstance(logits, (tuple, list)):
            dim0 = logits[0]
        else:
            dim0 = logits
        action_idx = int(dim0.argmax(dim=-1).item())

        if self._dyn == 'classic':
            long_i = action_idx // len(_STEER_V)
            lat_i  = action_idx % len(_STEER_V)
            a_long     = _ACCEL_V[long_i]
            steer_rad  = _STEER_V[lat_i]
            carla_s = max(-1.0, min(1.0, steer_rad / _MAX_STEER_RAD))
            if a_long >= 0:
                return carla.VehicleControl(steer=carla_s,
                                            throttle=min(1.0, a_long / _MAX_ACCEL),
                                            brake=0.0)
            return carla.VehicleControl(steer=carla_s, throttle=0.0,
                                        brake=min(1.0, -a_long / _MAX_DECEL))

        # Jerk: integrate to get acceleration, then convert
        long_i = action_idx // len(_JERK_LAT)
        lat_i  = action_idx  % len(_JERK_LAT)
        self._a_long = max(-_MAX_DECEL, min(_MAX_ACCEL,
                           self._a_long + _JERK_LONG[long_i] * _DT))
        self._a_lat  = max(-4.0, min(4.0,
                           self._a_lat  + _JERK_LAT[lat_i]  * _DT))
        return self._accel_to_control(self._a_long, self._a_lat)

    def _accel_to_control(self, a_long, a_lat):
        """Convert (a_long, a_lat) in m/s² to carla.VehicleControl."""
        # Throttle / brake
        if a_long >= 0:
            throttle = min(1.0, a_long / _MAX_ACCEL)
            brake    = 0.0
        else:
            throttle = 0.0
            brake    = min(1.0, -a_long / _MAX_DECEL)

        # Steering via bicycle model: delta = atan(a_lat * L / v²)
        vel   = self.vehicle.get_velocity()
        speed = math.hypot(vel.x, vel.y)
        v2    = max(speed ** 2, 1.0)    # avoid division by zero at standstill
        steer_rad = math.atan2(a_lat * _WHEELBASE, v2)
        carla_s   = max(-1.0, min(1.0, steer_rad / _MAX_STEER_RAD))

        return carla.VehicleControl(steer=carla_s, throttle=throttle, brake=brake)
