'''Functions relevant to vehicle movement'''

#  Copyright (c) 2021 European Union
#  *
#  Licensed under the EUPL, Version 1.2 or – as soon they will be approved by the
#  European Commission – subsequent versions of the EUPL (the "Licence");
#  You may not use this work except in compliance with the Licence.
#  You may obtain a copy of the Licence at:
#  *
#  https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12
#  *
#  Unless required by applicable law or agreed to in writing,
#  software distributed under the Licence is distributed on an "AS IS" basis,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the Licence for the specific language governing permissions and limitations
#  under the Licence.
#
#

from . import vehicle as vi          # Local package import: vehicle module (aliased as vi)
import numpy as np                   # Numerical arrays and vectorized math
import warnings                      # Imported but NOT used in this file (can be removed if unnecessary)


def create_profile_cutting_in(init_pos, init_long_speed, lateral_speed, iterations, freq):
    """
    Build a simple kinematic profile for a "cut-in" vehicle:
      - Longitudinal speed: constant = init_long_speed
      - Lateral speed: constant = lateral_speed for long enough to reduce the initial lateral offset,
                      then 0 for the remaining samples
    Positions are obtained by discrete-time integration with dt = 1/freq using cumulative sums.

    Args:
        init_pos: tuple/list (x0, y0) initial position [m]
        init_long_speed: initial longitudinal speed [m/s] (kept constant)
        lateral_speed: lateral speed [m/s] during cut-in (sign sets direction)
        iterations: number of simulation samples
        freq: sampling frequency [Hz]
    """

    # Longitudinal speed profile: constant array of length `iterations`
    speed_profile_long = np.array([init_long_speed] * iterations)

    if lateral_speed != 0:
        # Duration of the lateral cut-in (in samples).
        # Approx time needed: |y0| / |v_lat| seconds
        # Convert to samples: freq * time
        # Uses floor division (//) then +1 sample (ensures at least 1 sample)
        cut_in_duration = int(np.abs(freq * init_pos[1]) // np.abs(lateral_speed) + 1)

        # Lateral speed: constant for cut_in_duration, then 0 afterwards
        speed_profile_lat = np.array(
            [lateral_speed] * cut_in_duration + [0] * (iterations - cut_in_duration)
        )
    else:
        # No lateral motion
        speed_profile_lat = np.array([0.] * iterations)

    # Safety truncation in case cut_in_duration > iterations
    speed_profile_lat = speed_profile_lat[:iterations]

    # Discrete integration for positions:
    # x[k] = x0 + sum_{j<=k} v_x[j] / freq
    pos_profile_long = speed_profile_long.cumsum() / freq + init_pos[0]

    # y[k] = y0 + sum_{j<=k} v_y[j] / freq
    pos_profile_lat = speed_profile_lat.cumsum() / freq + init_pos[1]

    # Create vehicle object and attach profiles
    veh = vi.vehicle()
    veh.speed_profile_lat = speed_profile_lat
    veh.speed_profile_long = speed_profile_long
    veh.pos_profile_lat = pos_profile_lat
    veh.pos_profile_long = pos_profile_long

    return veh


def create_profile_decel(init_pos, deceleration, init_long_speed, iterations, freq):  ### NO JERK, no nothing
    """
    Build a simple longitudinal deceleration profile with constant deceleration (no jerk modeling):
      v_x[k] = v0 - k * deceleration / freq
    Then clamp negative speeds to 0. Lateral speed is always 0.

    Args:
        init_pos: (x0, y0) initial position [m]
        deceleration: positive deceleration magnitude [m/s^2] (speed reduction rate)
        init_long_speed: initial longitudinal speed v0 [m/s]
        iterations: number of samples
        freq: sampling frequency [Hz]
    """

    # Longitudinal speed decreases linearly with sample index.
    # NOTE: if `deceleration` is negative, this becomes acceleration instead of braking.
    speed_profile_long = np.array(
        init_long_speed - np.arange(0, iterations, 1) * deceleration / freq
    )

    # Clamp: do not allow negative speed
    speed_profile_long[speed_profile_long < 0] = 0

    # No lateral motion
    speed_profile_lat = np.array([0] * iterations)

    # Discrete integration for positions
    pos_profile_long = speed_profile_long.cumsum() / freq + init_pos[0]
    pos_profile_lat = speed_profile_lat.cumsum() / freq + init_pos[1]

    veh = vi.vehicle()
    veh.speed_profile_lat = speed_profile_lat
    veh.speed_profile_long = speed_profile_long
    veh.pos_profile_lat = pos_profile_lat
    veh.pos_profile_long = pos_profile_long

    return veh


def control(ego_veh, cutting_in_veh, freq, model_check, model_react, i):
    """
    One control/update step for the ego vehicle (from index i to i+1) given a cutting-in vehicle.

    Flow:
      1) Read current ego speeds (long/lat) at sample i
      2) Evaluate safety via model_check(...)
      3) If safe and ego was already safe:
            follow the preplanned speed at i+1 but enforce acceleration limits
         If safe but ego was previously unsafe:
            hold current speeds (no change)
         If not safe:
            apply reactive behavior model_react(...) and mark ego as unsafe
      4) Write speeds at i+1 and integrate positions with a simple Euler step
      5) Perform a simple overlap-based collision check using vehicle length/width

    Args:
        ego_veh: ego vehicle object with profiles and limits (max_a_CF, max_a_lat, etc.)
        cutting_in_veh: other vehicle object with its profiles
        freq: sampling frequency [Hz]
        model_check: callable that returns True if safe, else False
        model_react: callable that returns (new_speed_long, new_speed_lat) in unsafe case
        i: current index (must satisfy i+1 < profile length)
    """

    # Current ego longitudinal and lateral speeds at sample i
    speed_log = ego_veh.speed_profile_long[i]
    speed_lat = ego_veh.speed_profile_lat[i]

    # Safety check: external model, based on gaps/TTC/overlap/comfort constraints, etc.
    safe = model_check(ego_veh, cutting_in_veh, speed_log, speed_lat, freq, i)

    if safe and ego_veh.safe:
        # Case: currently safe AND ego was already in a "safe" mode.
        # Follow the precomputed/reference speed at i+1, but clip the change by acceleration limits.

        # Longitudinal: limit delta-v per step by max_a_CF / freq
        new_speed_long = min(ego_veh.speed_profile_long[i + 1], speed_log + ego_veh.max_a_CF / freq)
        new_speed_long = max(new_speed_long,                 speed_log - ego_veh.max_a_CF / freq)

        # Lateral: limit delta-v per step by max_a_lat / freq
        new_speed_lat = min(ego_veh.speed_profile_lat[i + 1], speed_lat + ego_veh.max_a_lat / freq)
        new_speed_lat = max(new_speed_lat,                    speed_lat - ego_veh.max_a_lat / freq)

    elif safe and not ego_veh.safe:
        # Case: situation is safe now, but ego had previously switched to unsafe/reactive state.
        # Here you "freeze" speeds (could be interpreted as a stabilization/recovery behavior).
        new_speed_long, new_speed_lat = speed_log, speed_lat

    else:
        # Case: not safe => apply reactive behavior (e.g., braking/avoidance)
        new_speed_long, new_speed_lat = model_react(ego_veh, speed_log, freq)
        ego_veh.safe = False

    # Write next-step speeds
    ego_veh.speed_profile_long[i + 1] = new_speed_long
    ego_veh.speed_profile_lat[i + 1] = new_speed_lat

    # Integrate next-step positions.
    # NOTE: this uses the *new* speed (i+1) to propagate position from i to i+1 (semi-implicit Euler style).
    ego_veh.pos_profile_long[i + 1] = ego_veh.pos_profile_long[i] + new_speed_long / freq
    ego_veh.pos_profile_lat[i + 1] = ego_veh.pos_profile_lat[i] + new_speed_lat / freq

    # Collision check (axis-aligned overlap in longitudinal and lateral axes):
    # Overlap laterally if |dy| < (w_ego/2 + w_cut/2)
    # Overlap longitudinally if |dx| < (L_ego/2 + L_cut/2)
    #
    # IMPORTANT readability note:
    # The original code contains expressions like "+\ - ego_veh.width/2".
    # This is equivalent to subtracting (i.e., "a + -b" == "a - b").
    if abs(ego_veh.pos_profile_lat[i] - cutting_in_veh.pos_profile_lat[i]) +\
            - ego_veh.width / 2 - cutting_in_veh.width / 2 < 0 and \
            abs(ego_veh.pos_profile_long[i] - cutting_in_veh.pos_profile_long[i]) - ego_veh.length / 2 + \
            - cutting_in_veh.length / 2 < 0:

        # Mark crash and store a simple crash type the first time it happens.
        if not ego_veh.crash:
            # crash_type convention:
            # 1 if ego is ahead (larger x), else 2 if ego is behind
            if ego_veh.pos_profile_long[i] > cutting_in_veh.pos_profile_long[i]:
                ego_veh.crash_type = 1
            else:
                ego_veh.crash_type = 2

        ego_veh.crash = True