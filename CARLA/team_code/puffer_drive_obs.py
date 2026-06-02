"""
Observation adaptor: CARLA world state → PufferDrive4 flat float32 vector.

Layout (matches DriveBackbone.forward slicing in pufferlib/ocean/torch.py):

  [ego:10] [reward_coefs:0or17] [goals:9] [partners:128]
  [lanes:lane*7] [boundaries:boundary*7] [traffic:traffic*7]

All normalisation constants are read from the training config.yaml so the
adaptor produces the exact vector the loaded checkpoint expects.  Call
PufferDriveObsAdapter.from_config(vehicle, world_map, tls, rss, cfg) to
build an instance with the right constants for a given model.

Reward-conditioning encoding (17 floats, drive.h REWARD_BOUNDS):
  obs_i = 2 * clamp((coef - min) / (max - min), 0, 1) - 1   ∈ [-1, 1]
For CARLA eval we use the training-default (non-random) coefficient values.
"""

import math
import carla
import numpy as np

# ─── Fixed constants from drive.h (not per-model) ────────────────────────────
MAX_SPEED          = 40.0
Z_BUFFER           = 4.0
LANE_DISTANCE_NORM = 4.0
MAX_STOPPED_SEC    = 60.0
PADDED             = -0.001
LANE_WIDTH         = 3.7   # m, fixed in drive.h

# Reward-conditioning bounds (order = drive.h REWARD_COEF_* enum)
# index: (min, max)
_RC_BOUNDS = [
    (2.0,    12.0),    # 0  GOAL_RADIUS
    (0.0,    20.0),    # 1  GOAL_SPEED
    (0.0,     3.0),    # 2  COLLISION
    (0.0,     3.0),    # 3  OFFROAD
    (0.0,     0.1),    # 4  COMFORT
    (2.5e-4, 2.5e-2),  # 5  LANE_ALIGN
    (0.0,     1.0),    # 6  VEL_ALIGN
    (2.5e-4, 7.5e-3),  # 7  LANE_CENTER
    (-0.5,    0.5),    # 8  CENTER_BIAS
    (0.0,     5e-3),   # 9  VELOCITY
    (2.5e-4, 7.5e-3),  # 10 REVERSE
    (0.0,     1.0),    # 11 STOP_LINE
    (0.0,     5e-5),   # 12 TIMESTEP
    (0.0,     1.0),    # 13 OVERSPEED
    (0.8,    1.25),    # 14 THROTTLE  (scaling factor, 1.0 at eval)
    (0.8,    1.25),    # 15 STEER
    (0.666,   1.5),    # 16 ACC
]

# ─── Traffic control enums ────────────────────────────────────────────────────
TC_NONE, TC_LIGHT, TC_STOP = 0, 1, 2
TS_UNKNOWN, TS_RED, TS_YELLOW, TS_GREEN, TS_OFF = 0, 1, 2, 3, 4

_TL_STATE = {
    carla.TrafficLightState.Red:     TS_RED,
    carla.TrafficLightState.Yellow:  TS_YELLOW,
    carla.TrafficLightState.Green:   TS_GREEN,
    carla.TrafficLightState.Off:     TS_OFF,
    carla.TrafficLightState.Unknown: TS_UNKNOWN,
}

_SOLID_MARK = {
    carla.LaneMarkingType.Solid,
    carla.LaneMarkingType.SolidSolid,
    carla.LaneMarkingType.SolidBroken,
    carla.LaneMarkingType.BrokenSolid,
    carla.LaneMarkingType.Curb,
}


def _to_ego(wx, wy, ex, ey, yaw):
    """World (wx, wy) → ego-frame (forward, lateral)."""
    dx, dy = wx - ex, wy - ey
    c, s   = math.cos(yaw), math.sin(yaw)
    return dx * c + dy * s, -dx * s + dy * c


def _rc_encode(value, lo, hi):
    """Encode one reward coefficient: map [lo,hi] → [-1,1]."""
    span = hi - lo + 1e-8
    return 2.0 * max(0.0, min(1.0, (value - lo) / span)) - 1.0


class PufferDriveObsAdapter:
    """
    Converts CARLA world state to a PufferDrive4-compatible flat float32 vector.

    Build via PufferDriveObsAdapter.from_config() (reads model config.yaml)
    or pass explicit kwargs for testing.

    Call reset() at the start of every route, then:
        obs = adapter.get_observation(waypoint_route, vehicles_all,
                                       walkers_all, timestamp)
    """

    # ── Constructor ───────────────────────────────────────────────────────────
    def __init__(
        self,
        vehicle,
        world_map,
        list_traffic_lights,
        stop_sign_criteria,
        *,
        # ── per-model normalisation constants ──
        max_goal_position      = 100.0,
        max_position           = 100.0,
        max_veh_len            = 15.0,
        max_veh_width          = 10.0,
        max_seg_len            = 5.0,
        max_seg_width          = 5.0,
        max_tc_dist            = 100.0,
        agent_obs_dist         = 100.0,
        road_obs_front         = 100.0,
        road_obs_behind        = 20.0,
        road_obs_side          = 30.0,
        # ── observation counts ──
        max_partner            = 16,
        max_lane               = 80,
        max_boundary           = 80,
        max_traffic            = 4,
        n_goals                = 3,
        # ── reward conditioning ──
        reward_conditioning    = False,
        reward_coef_values     = None,   # list[float] len=17 or None
    ):
        self.vehicle             = vehicle
        self.world_map           = world_map
        self.list_tls            = list_traffic_lights
        self.stop_sign_criteria  = stop_sign_criteria

        # normalisation
        self.max_goal_pos    = max_goal_position
        self.max_pos         = max_position
        self.max_veh_len     = max_veh_len
        self.max_veh_width   = max_veh_width
        self.max_seg_len     = max_seg_len
        self.max_seg_width   = max_seg_width
        self.max_tc_dist     = max_tc_dist
        self.agent_dist      = agent_obs_dist
        self.road_front      = road_obs_front
        self.road_behind     = road_obs_behind
        self.road_side       = road_obs_side

        # counts
        self.max_partner  = max_partner
        self.max_lane     = max_lane
        self.max_boundary = max_boundary
        self.max_traffic  = max_traffic
        self.n_goals      = n_goals

        # reward conditioning
        self.reward_conditioning = reward_conditioning
        if reward_conditioning:
            if reward_coef_values is None:
                # Default: mid-point of each bound
                reward_coef_values = [(lo + hi) / 2.0 for lo, hi in _RC_BOUNDS]
            assert len(reward_coef_values) == len(_RC_BOUNDS)
            self._rc_obs = np.array(
                [_rc_encode(v, lo, hi) for v, (lo, hi) in zip(reward_coef_values, _RC_BOUNDS)],
                dtype=np.float32,
            )
        else:
            self._rc_obs = np.empty(0, dtype=np.float32)

        self._stopped_time = 0.0
        self._prev_time    = None

    @classmethod
    def from_config(cls, vehicle, world_map, list_traffic_lights,
                    stop_sign_criteria, cfg):
        """
        Build the adapter from the training config.yaml dict.

        Parameters
        ----------
        cfg : dict  (yaml.safe_load of experiment_dir/config.yaml)
        """
        env = cfg.get('env', {})

        def _f(k, default): return float(env.get(k, default))
        def _i(k, default): return int(env.get(k, default))

        rw_cond = str(env.get('reward_conditioning', 'False')).lower() == 'true'

        # Build eval reward coef vector from training defaults
        rc_values = None
        if rw_cond:
            rc_values = [
                _f('goal_radius',              2.0),    # 0 GOAL_RADIUS
                _f('goal_speed',               3.0),    # 1 GOAL_SPEED
                _f('reward_vehicle_collision', 1.0),    # 2 COLLISION
                _f('reward_offroad_collision', 1.0),    # 3 OFFROAD
                _f('reward_comfort',           0.05),   # 4 COMFORT
                _f('reward_lane_align',        0.025),  # 5 LANE_ALIGN
                _f('reward_vel_align',         1.0),    # 6 VEL_ALIGN
                _f('reward_lane_center',       0.0038), # 7 LANE_CENTER
                _f('reward_center_bias',       0.0),    # 8 CENTER_BIAS
                _f('reward_velocity',          0.0025), # 9 VELOCITY
                _f('reward_reverse',           0.005),  # 10 REVERSE
                _f('reward_stop_line',         1.0),    # 11 STOP_LINE
                _f('reward_timestep',          2.5e-5), # 12 TIMESTEP
                _f('reward_overspeed',         0.05),   # 13 OVERSPEED
                1.0,                                    # 14 THROTTLE (eval=1)
                1.0,                                    # 15 STEER    (eval=1)
                1.0,                                    # 16 ACC      (eval=1)
            ]

        return cls(
            vehicle, world_map, list_traffic_lights, stop_sign_criteria,
            max_goal_position   = _f('obs_norm_goal_offset_m',        100.0),
            max_position        = _f('obs_norm_xy_offset_m',          100.0),
            max_veh_len         = _f('obs_norm_veh_length_m',          15.0),
            max_veh_width       = _f('obs_norm_veh_width_m',           10.0),
            max_seg_len         = _f('obs_norm_road_seg_length_m',      5.0),
            max_seg_width       = _f('obs_norm_road_seg_width_m',       5.0),
            max_tc_dist         = _f('obs_range_traffic_control_m',   100.0),
            agent_obs_dist      = _f('obs_range_partner_m',           100.0),
            road_obs_front      = _f('obs_range_road_front_m',        100.0),
            road_obs_behind     = _f('obs_range_road_behind_m',        20.0),
            road_obs_side       = _f('obs_range_road_side_m',          30.0),
            max_partner         = _i('obs_slots_partners_n',             16),
            max_lane            = _i('obs_slots_lane_n',                 80),
            max_boundary        = _i('obs_slots_boundary_n',             80),
            max_traffic         = _i('obs_slots_traffic_controls_n',      4),
            n_goals             = _i('num_target_waypoints',               3),
            reward_conditioning = rw_cond,
            reward_coef_values  = rc_values,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self):
        self._stopped_time = 0.0
        self._prev_time    = None

    def get_observation(self, waypoint_route, vehicles_all, walkers_all, timestamp):
        """
        Build the full flat float32 observation vector.

        Layout:
          [ego:10] [reward_coefs:0or17] [goals:n_goals*3]
          [partners:max_partner*8] [lanes:max_lane*7]
          [boundaries:max_boundary*7] [traffic:max_traffic*7]
        """
        dt = self._dt(timestamp)
        return np.concatenate([
            self._ego(dt),
            self._rc_obs,            # 0 or 17 floats, pre-computed in __init__
            self._goals(waypoint_route),
            self._partners(vehicles_all, walkers_all),
            self._lanes(waypoint_route),
            self._boundaries(waypoint_route),
            self._traffic(),
        ])

    # ── Private helpers ───────────────────────────────────────────────────────

    def _dt(self, timestamp):
        dt = 0.1 if self._prev_time is None else max(0.01, timestamp - self._prev_time)
        self._prev_time = timestamp
        return dt

    def _ego_pose(self):
        tf = self.vehicle.get_transform()
        return tf.location, math.radians(tf.rotation.yaw)

    def _ego(self, dt):
        """10 ego features (jerk dynamics)."""
        loc, yaw = self._ego_pose()
        vel  = self.vehicle.get_velocity()
        acc  = self.vehicle.get_acceleration()
        ctrl = self.vehicle.get_control()
        bb   = self.vehicle.bounding_box

        c, s    = math.cos(yaw), math.sin(yaw)
        fwd_spd = vel.x * c + vel.y * s
        a_long  = acc.x * c + acc.y * s
        a_lat   = -acc.x * s + acc.y * c

        self._stopped_time = (self._stopped_time + dt) if abs(fwd_spd) < 0.2 else 0.0

        MAX_STEER = math.radians(70.0)
        steer_rad = ctrl.steer * MAX_STEER

        wp = self.world_map.get_waypoint(loc, project_to_road=True,
                                          lane_type=carla.LaneType.Driving)
        lane_dist, lane_cos, lane_spd = 0.0, 1.0, MAX_SPEED
        if wp is not None:
            wl   = wp.transform.location
            wyaw = math.radians(wp.transform.rotation.yaw)
            wc, ws = math.cos(wyaw), math.sin(wyaw)
            dx, dy = loc.x - wl.x, loc.y - wl.y
            lane_dist = -dx * ws + dy * wc
            lane_cos  = math.cos(yaw - wyaw)
            raw_limit = self.vehicle.get_speed_limit()
            lane_spd  = (raw_limit / 3.6) if raw_limit else MAX_SPEED

        return np.array([
            fwd_spd / MAX_SPEED,
            min(1.0, bb.extent.y * 2.0 / self.max_veh_width),
            min(1.0, bb.extent.x * 2.0 / self.max_veh_len),
            steer_rad / MAX_STEER,
            a_long / 15.0,   # JERK_LONG_ABS
            a_lat  /  4.0,   # JERK_LAT_ABS
            float(np.clip(lane_dist / LANE_DISTANCE_NORM, -1.0, 1.0)),
            lane_cos,
            lane_spd / MAX_SPEED,
            min(1.0, self._stopped_time / MAX_STOPPED_SEC),
        ], dtype=np.float32)

    def _goals(self, waypoint_route):
        """n_goals × 3 floats – static target waypoints in ego frame."""
        loc, yaw = self._ego_pose()
        ex, ey, ez = loc.x, loc.y, loc.z
        out = np.zeros(self.n_goals * 3, dtype=np.float32)
        if not waypoint_route:
            return out

        targets  = [20.0 + i * 20.0 for i in range(self.n_goals)]  # 20, 40, 60 m
        gi       = 0
        cum      = 0.0
        prev_loc = loc

        for wp_tf, _ in waypoint_route:
            wl    = wp_tf.location
            cum  += prev_loc.distance(wl)
            prev_loc = wl
            while gi < self.n_goals and cum >= targets[gi]:
                fwd, lat = _to_ego(wl.x, wl.y, ex, ey, yaw)
                b = gi * 3
                out[b]     = fwd / self.max_goal_pos
                out[b + 1] = lat / self.max_goal_pos
                out[b + 2] = float(np.clip((wl.z - ez) / Z_BUFFER, -1.0, 1.0))
                gi += 1
            if gi >= self.n_goals:
                break

        if gi < self.n_goals:
            last_wl = waypoint_route[-1][0].location
            fwd, lat = _to_ego(last_wl.x, last_wl.y, ex, ey, yaw)
            rz = float(np.clip((last_wl.z - ez) / Z_BUFFER, -1.0, 1.0))
            while gi < self.n_goals:
                b = gi * 3
                out[b], out[b+1], out[b+2] = fwd/self.max_goal_pos, lat/self.max_goal_pos, rz
                gi += 1
        return out

    def _partners(self, vehicles_all, walkers_all):
        """max_partner × 8 floats."""
        obs = np.full((self.max_partner, 8), PADDED, dtype=np.float32)
        loc, yaw = self._ego_pose()
        ex, ey, ez = loc.x, loc.y, loc.z
        ego_id = self.vehicle.id

        actors = []
        for a in list(vehicles_all) + list(walkers_all):
            if a.id == ego_id:
                continue
            al = a.get_location()
            d  = loc.distance(al)
            if d <= self.agent_dist:
                actors.append((d, a))
        actors.sort(key=lambda x: x[0])

        for i, (_, a) in enumerate(actors[:self.max_partner]):
            al  = a.get_location()
            av  = a.get_velocity()
            atf = a.get_transform()
            bb  = a.bounding_box
            fwd, lat = _to_ego(al.x, al.y, ex, ey, yaw)
            rz   = (al.z - ez) / Z_BUFFER
            ayaw = math.radians(atf.rotation.yaw)
            obs[i] = [
                fwd / self.max_pos,
                lat / self.max_pos,
                float(np.clip(rz, -1.0, 1.0)),
                min(1.0, bb.extent.x * 2.0 / self.max_veh_len),
                min(1.0, bb.extent.y * 2.0 / self.max_veh_width),
                math.cos(ayaw - yaw),
                math.sin(ayaw - yaw),
                math.hypot(av.x, av.y) / MAX_SPEED,
            ]
        return obs.flatten()

    def _collect_wps(self, waypoint_route, max_n, adj_lanes=True):
        """Collect up to max_n carla.Waypoints within the obs box."""
        loc, yaw = self._ego_pose()
        ex, ey, ez = loc.x, loc.y, loc.z
        c, s = math.cos(yaw), math.sin(yaw)
        WP_STEP = min(self.max_seg_len, 5.0)

        def in_box(wl):
            dx, dy = wl.x - ex, wl.y - ey
            fwd = dx * c + dy * s
            lat = abs(-dx * s + dy * c)
            return (-self.road_behind <= fwd <= self.road_front
                    and lat <= self.road_side
                    and abs(wl.z - ez) < Z_BUFFER)

        seen, result = set(), []
        for wp_tf, _ in waypoint_route:
            if len(result) >= max_n:
                break
            wl = wp_tf.location
            if not in_box(wl):
                continue
            wp = self.world_map.get_waypoint(wl, project_to_road=True,
                                              lane_type=carla.LaneType.Driving)
            if wp is None or wp.id in seen:
                continue
            seen.add(wp.id)
            result.append(wp)
            if adj_lanes:
                for adj in (wp.get_left_lane(), wp.get_right_lane()):
                    if len(result) >= max_n:
                        break
                    if (adj and adj.lane_type == carla.LaneType.Driving
                            and adj.id not in seen
                            and in_box(adj.transform.location)):
                        seen.add(adj.id)
                        result.append(adj)

        # Densify if still under max_n
        if len(result) < max_n:
            for wp_tf, _ in waypoint_route:
                if len(result) >= max_n:
                    break
                base = self.world_map.get_waypoint(
                    wp_tf.location, project_to_road=True,
                    lane_type=carla.LaneType.Driving)
                if base is None:
                    continue
                for sub in base.next(WP_STEP):
                    if sub.id not in seen and in_box(sub.transform.location):
                        seen.add(sub.id)
                        result.append(sub)
                        if len(result) >= max_n:
                            break
        return result

    def _lanes(self, waypoint_route):
        """max_lane × 7 floats."""
        obs = np.full((self.max_lane, 7), PADDED, dtype=np.float32)
        loc, yaw = self._ego_pose()
        ex, ey, ez = loc.x, loc.y, loc.z
        WP_STEP = min(self.max_seg_len, 5.0)

        for i, wp in enumerate(self._collect_wps(waypoint_route, self.max_lane)):
            wl   = wp.transform.location
            wyaw = math.radians(wp.transform.rotation.yaw)
            fwd, lat = _to_ego(wl.x, wl.y, ex, ey, yaw)
            obs[i] = [
                fwd / self.max_pos,
                lat / self.max_pos,
                float(np.clip((wl.z - ez) / Z_BUFFER, -1.0, 1.0)),
                WP_STEP / self.max_seg_len,
                LANE_WIDTH / self.max_seg_width,
                math.cos(wyaw - yaw),
                math.sin(wyaw - yaw),
            ]
        return obs.flatten()

    def _boundaries(self, waypoint_route):
        """max_boundary × 7 floats."""
        obs  = np.full((self.max_boundary, 7), PADDED, dtype=np.float32)
        loc, yaw = self._ego_pose()
        ex, ey, ez = loc.x, loc.y, loc.z
        WP_STEP = min(self.max_seg_len, 5.0)

        wps  = self._collect_wps(waypoint_route, self.max_boundary * 2)
        bpts = []
        for wp in wps:
            if len(bpts) >= self.max_boundary:
                break
            wl   = wp.transform.location
            wyaw = math.radians(wp.transform.rotation.yaw)
            lw   = wp.lane_width
            c_h, s_h = math.cos(wyaw), math.sin(wyaw)
            lp = (-s_h,  c_h)
            rp = ( s_h, -c_h)
            lm = wp.left_lane_marking
            rm = wp.right_lane_marking
            half = lw / 2.0
            if lm and lm.type in _SOLID_MARK:
                bpts.append((wl.x + lp[0]*half, wl.y + lp[1]*half, wl.z, wyaw))
            if rm and rm.type in _SOLID_MARK:
                bpts.append((wl.x + rp[0]*half, wl.y + rp[1]*half, wl.z, wyaw))

        for i, (bx, by, bz, byaw) in enumerate(bpts[:self.max_boundary]):
            fwd, lat = _to_ego(bx, by, ex, ey, yaw)
            obs[i] = [
                fwd / self.max_pos,
                lat / self.max_pos,
                float(np.clip((bz - ez) / Z_BUFFER, -1.0, 1.0)),
                WP_STEP / self.max_seg_len,
                LANE_WIDTH / self.max_seg_width,
                math.cos(byaw - yaw),
                math.sin(byaw - yaw),
            ]
        return obs.flatten()

    def _traffic(self):
        """max_traffic × 7 floats."""
        obs   = np.zeros((self.max_traffic, 7), dtype=np.float32)
        loc, yaw = self._ego_pose()
        ex, ey, ez = loc.x, loc.y, loc.z
        ctrls = []

        for actor, center, tl_wps in self.list_tls:
            dist = loc.distance(center)
            if dist > self.max_tc_dist:
                continue
            state = _TL_STATE.get(actor.get_state(), TS_UNKNOWN)
            l1 = tl_wps[0].transform.location  if tl_wps else center
            l2 = tl_wps[-1].transform.location if tl_wps else center
            f1, lat1 = _to_ego(l1.x, l1.y, ex, ey, yaw)
            f2, lat2 = _to_ego(l2.x, l2.y, ex, ey, yaw)
            mz = float(np.clip(((l1.z + l2.z) * 0.5 - ez) / Z_BUFFER, -1.0, 1.0))
            ctrls.append((dist, [f1/self.max_pos, lat1/self.max_pos,
                                  f2/self.max_pos, lat2/self.max_pos,
                                  mz, float(TC_LIGHT), float(state)]))

        for sign in self.stop_sign_criteria.list_stop_signs:
            sl   = sign.get_transform().location
            dist = loc.distance(sl)
            if dist > self.max_tc_dist:
                continue
            fwd, lat = _to_ego(sl.x, sl.y, ex, ey, yaw)
            mz = float(np.clip((sl.z - ez) / Z_BUFFER, -1.0, 1.0))
            ctrls.append((dist, [fwd/self.max_pos, lat/self.max_pos,
                                  fwd/self.max_pos, lat/self.max_pos,
                                  mz, float(TC_STOP), float(TS_RED)]))

        ctrls.sort(key=lambda x: x[0])
        for i, (_, feat) in enumerate(ctrls[:self.max_traffic]):
            obs[i] = feat
        return obs.flatten()
