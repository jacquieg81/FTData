#!/usr/bin/env python3
"""Approximate implementation inspired by DOI: 10.1007/s12369-025-01216-7.

This script follows the paper's high-level two-module structure:
1) Interaction-force filtering module (proprioceptive + exteroceptive cues).
2) Bio-inspired object release policy module for robot-to-human handover.

Notes:
- This is a pragmatic engineering implementation based on public metadata/abstract-level details.
- It is designed to run with rosbridge (roslibpy), matching this workspace's setup.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import roslibpy


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _smoothstep(x: float) -> float:
    x = _clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class VectorKalman3:
    """Simple 3-axis Kalman filter for force vectors."""

    def __init__(self, q: float = 1e-4, r: float = 5e-3):
        self.x = np.zeros(3, dtype=float)
        self.P = np.eye(3, dtype=float) * 1e-2
        self.Q = np.eye(3, dtype=float) * q
        self.R = np.eye(3, dtype=float) * r
        self.initialized = False

    def seed(self, v: np.ndarray) -> None:
        self.x = np.asarray(v, dtype=float).reshape(3,)
        self.P = np.eye(3, dtype=float) * 1e-2
        self.initialized = True

    def update(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float).reshape(3,)
        if not self.initialized:
            self.seed(y)
            return self.x.copy()

        # Predict with A = I
        x_prior = self.x
        P_prior = self.P + self.Q

        # Update
        S = P_prior + self.R
        K = P_prior @ np.linalg.inv(S)
        self.x = x_prior + K @ (y - x_prior)
        self.P = (np.eye(3, dtype=float) - K) @ P_prior
        return self.x.copy()


@dataclass
class InteractionEstimate:
    raw_force: np.ndarray
    bias: np.ndarray
    external_force: np.ndarray
    filtered_force: np.ndarray
    force_norm: float
    contact_confidence: float
    contact: bool


class InteractionForceModule:
    """Module 1: filter and interpret interaction forces.

    Behavior:
    - Maintains a slowly adapting force bias (sensor/grasp baseline).
    - Computes external force = raw_force - bias.
    - Kalman-filters external force.
    - Produces contact confidence for release logic.
    """

    def __init__(
        self,
        delta_thresh: float = 0.03,
        bias_alpha: float = 0.005,
        bias_seed_count: int = 20,
        contact_force_threshold: float = 2.0,
        contact_conf_threshold: float = 0.55,
        q: float = 1e-4,
        r: float = 5e-3,
    ):
        self.delta_thresh = float(delta_thresh)
        self.bias_alpha = float(bias_alpha)
        self.bias_seed_count = int(max(3, bias_seed_count))
        self.contact_force_threshold = float(contact_force_threshold)
        self.contact_conf_threshold = float(contact_conf_threshold)

        self.bias = np.zeros(3, dtype=float)
        self.last_raw = np.zeros(3, dtype=float)
        self.seed_samples = []
        self.bias_initialized = False

        self.kf = VectorKalman3(q=q, r=r)
        self.last_force_norm = 0.0
        self.last_t = None

    def update(self, raw_force: np.ndarray, gripper_speed: float, t_now: float) -> InteractionEstimate:
        raw_force = np.asarray(raw_force, dtype=float).reshape(3,)
        delta = np.abs(raw_force - self.last_raw)
        still = bool(np.all(delta < self.delta_thresh))

        if not self.bias_initialized:
            self.seed_samples.append(raw_force.copy())
            if len(self.seed_samples) >= self.bias_seed_count:
                self.bias = np.mean(np.vstack(self.seed_samples), axis=0)
                self.seed_samples.clear()
                self.bias_initialized = True
        else:
            # Only update bias when the system is still and gripper is slow.
            if still and abs(gripper_speed) < 0.02:
                self.bias = (1.0 - self.bias_alpha) * self.bias + self.bias_alpha * raw_force

        external_force = raw_force - self.bias
        filtered_force = self.kf.update(external_force)
        force_norm = float(np.linalg.norm(filtered_force))

        dt = None
        dforce_dt = 0.0
        if self.last_t is not None:
            dt = max(t_now - self.last_t, 1e-6)
            dforce_dt = (force_norm - self.last_force_norm) / dt

        # Confidence combines absolute force and trend. Squashed to [0,1].
        force_term = force_norm / max(self.contact_force_threshold, 1e-6)
        trend_term = _clamp(dforce_dt / 15.0, -1.0, 1.0)
        conf_raw = 0.75 * force_term + 0.25 * max(0.0, trend_term)
        contact_confidence = 1.0 / (1.0 + math.exp(-4.0 * (conf_raw - 1.0)))
        contact = bool((force_norm > self.contact_force_threshold) and (contact_confidence > self.contact_conf_threshold))

        self.last_raw = raw_force.copy()
        self.last_force_norm = force_norm
        self.last_t = t_now

        return InteractionEstimate(
            raw_force=raw_force,
            bias=self.bias.copy(),
            external_force=external_force,
            filtered_force=filtered_force,
            force_norm=force_norm,
            contact_confidence=contact_confidence,
            contact=contact,
        )


class BioInspiredReleaseModule:
    """Module 2: handover release timing and duration.

    Inputs:
    - interaction estimate from force module
    - human reach speed (exteroceptive)
    - optional human hand distance

    Output:
    - desired gripper command (position, max_effort)
    """

    def __init__(
        self,
        start_closed: float = 0.0,
        end_open: float = 1.0,
        onset_threshold: float = 0.45,
        min_release_duration: float = 0.25,
        max_release_duration: float = 1.2,
    ):
        self.start_closed = float(start_closed)
        self.end_open = float(end_open)
        self.onset_threshold = float(onset_threshold)
        self.min_release_duration = float(min_release_duration)
        self.max_release_duration = float(max_release_duration)

        self.state = "HOLD"  # HOLD -> RELEASING -> DONE
        self.release_start_t = None
        self.release_duration = 0.6
        self.last_cmd_position = self.start_closed

    def _intent_index(self, force_norm: float, contact_conf: float, reach_speed: float, hand_distance: Optional[float]) -> float:
        # Normalize each cue into [0,1] with practical heuristics.
        f = _clamp(force_norm / 12.0, 0.0, 1.0)
        c = _clamp(contact_conf, 0.0, 1.0)
        v = _clamp(reach_speed / 1.0, 0.0, 1.0)
        if hand_distance is None:
            d_term = 0.5
        else:
            # Smaller distance should increase intent to release.
            d_term = 1.0 - _clamp(hand_distance / 0.6, 0.0, 1.0)

        # Weighted fusion of proprioceptive and exteroceptive terms.
        intent = 0.35 * f + 0.25 * c + 0.25 * v + 0.15 * d_term
        return _clamp(intent, 0.0, 1.0)

    def update(self, estimate: InteractionEstimate, reach_speed: float, hand_distance: Optional[float], t_now: float) -> tuple[float, float, str, float]:
        intent = self._intent_index(
            force_norm=estimate.force_norm,
            contact_conf=estimate.contact_confidence,
            reach_speed=reach_speed,
            hand_distance=hand_distance,
        )

        if self.state == "HOLD":
            if intent >= self.onset_threshold:
                self.state = "RELEASING"
                self.release_start_t = t_now
                # Faster reach/contact -> faster release duration.
                speed_factor = _clamp(reach_speed / 1.0, 0.0, 1.0)
                force_factor = _clamp(estimate.force_norm / 12.0, 0.0, 1.0)
                quickness = 0.6 * speed_factor + 0.4 * force_factor
                self.release_duration = self.max_release_duration - quickness * (self.max_release_duration - self.min_release_duration)

        if self.state == "RELEASING":
            if self.release_start_t is None:
                self.release_start_t = t_now
            tau = (t_now - self.release_start_t) / max(self.release_duration, 1e-3)
            phase = _smoothstep(tau)
            position = self.start_closed + phase * (self.end_open - self.start_closed)
            max_effort = (1.0 - phase) * 8.0 + 1.0
            self.last_cmd_position = position
            if tau >= 1.0:
                self.state = "DONE"
            return position, max_effort, self.state, intent

        if self.state == "DONE":
            return self.end_open, 1.0, self.state, intent

        # HOLD
        return self.start_closed, 10.0, self.state, intent


class HandoverPolicyNode:
    def __init__(self, args: argparse.Namespace):
        self.client = roslibpy.Ros(host=args.ros_host, port=args.ros_port)

        self.ft_sub = roslibpy.Topic(self.client, args.ft_topic, 'geometry_msgs/WrenchStamped')
        self.joint_sub = roslibpy.Topic(self.client, args.joint_topic, 'sensor_msgs/JointState')
        self.reach_speed_sub = roslibpy.Topic(self.client, args.reach_speed_topic, 'std_msgs/Float32')
        self.hand_distance_sub = roslibpy.Topic(self.client, args.hand_distance_topic, 'std_msgs/Float32')
        self.gripper_pub = roslibpy.Topic(self.client, args.command_topic, 'control_msgs/GripperCommand')

        self.force_module = InteractionForceModule(
            delta_thresh=args.delta_thresh,
            bias_alpha=args.bias_alpha,
            bias_seed_count=args.bias_seed_count,
            contact_force_threshold=args.contact_force_threshold,
            contact_conf_threshold=args.contact_conf_threshold,
            q=args.kf_q,
            r=args.kf_r,
        )
        self.release_module = BioInspiredReleaseModule(
            start_closed=args.closed_position,
            end_open=args.open_position,
            onset_threshold=args.release_onset,
            min_release_duration=args.min_release_duration,
            max_release_duration=args.max_release_duration,
        )

        self.last_raw_force = np.zeros(3, dtype=float)
        self.last_joint_pos = None
        self.last_joint_t = None
        self.gripper_speed = 0.0

        self.reach_speed = 0.0
        self.hand_distance = None

        self.latest_estimate = None
        self.last_status_t = 0.0

    def start(self) -> None:
        self.client.run()
        self.ft_sub.subscribe(self._on_ft)
        self.joint_sub.subscribe(self._on_joint)
        self.reach_speed_sub.subscribe(self._on_reach_speed)
        self.hand_distance_sub.subscribe(self._on_hand_distance)
        print('Handover policy node connected.')

    def stop(self) -> None:
        try:
            self.ft_sub.unsubscribe()
            self.joint_sub.unsubscribe()
            self.reach_speed_sub.unsubscribe()
            self.hand_distance_sub.unsubscribe()
            self.gripper_pub.unadvertise()
        except Exception:
            pass
        try:
            self.client.terminate()
        except Exception:
            pass

    def _on_ft(self, msg: dict) -> None:
        try:
            w = msg['wrench']['force']
        except Exception:
            w = msg.get('wrench', {}).get('force', {'x': 0.0, 'y': 0.0, 'z': 0.0})
        self.last_raw_force = np.array([float(w['x']), float(w['y']), float(w['z'])], dtype=float)

    def _on_joint(self, msg: dict) -> None:
        now = time.time()
        positions = msg.get('position', []) or []
        if len(positions) == 0:
            return

        # Use the first joint position as a crude aperture proxy if explicit opening
        # topic is not provided.
        curr = float(positions[0])
        if self.last_joint_pos is not None and self.last_joint_t is not None:
            dt = max(now - self.last_joint_t, 1e-6)
            self.gripper_speed = (curr - self.last_joint_pos) / dt
        self.last_joint_pos = curr
        self.last_joint_t = now

    def _on_reach_speed(self, msg: dict) -> None:
        self.reach_speed = float(msg.get('data', 0.0))

    def _on_hand_distance(self, msg: dict) -> None:
        self.hand_distance = float(msg.get('data', 0.0))

    def step(self) -> None:
        t_now = time.time()
        estimate = self.force_module.update(self.last_raw_force, self.gripper_speed, t_now)
        self.latest_estimate = estimate

        cmd_pos, cmd_effort, state, intent = self.release_module.update(
            estimate=estimate,
            reach_speed=self.reach_speed,
            hand_distance=self.hand_distance,
            t_now=t_now,
        )

        cmd_msg = {
            'command': {
                'position': float(cmd_pos),
                'max_effort': float(cmd_effort),
            }
        }
        try:
            self.gripper_pub.publish(roslibpy.Message(cmd_msg))
        except Exception:
            pass

        if t_now - self.last_status_t >= 0.2:
            self.last_status_t = t_now
            ef = estimate.filtered_force
            status = (
                f"state={state:9s} intent={intent:0.2f} "
                f"|Fext|={estimate.force_norm:0.2f} "
                f"conf={estimate.contact_confidence:0.2f} "
                f"reach_v={self.reach_speed:0.2f} "
                f"dist={'None' if self.hand_distance is None else f'{self.hand_distance:0.2f}'} "
                f"cmd_pos={cmd_pos:0.2f} "
                f"F=[{ef[0]:0.2f}, {ef[1]:0.2f}, {ef[2]:0.2f}]"
            )
            sys.stdout.write('\r' + status + ' ' * 12)
            sys.stdout.flush()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Approximate two-module handover policy (force filter + bio-inspired release).')

    p.add_argument('--ros-host', default='localhost')
    p.add_argument('--ros-port', type=int, default=9090)

    p.add_argument('--ft-topic', default='/ft_data')
    p.add_argument('--joint-topic', default='gripper/joint_states')
    p.add_argument('--reach-speed-topic', default='/human/reach_speed')
    p.add_argument('--hand-distance-topic', default='/human/hand_distance')
    p.add_argument('--command-topic', default='/gripper_command')

    p.add_argument('--delta-thresh', type=float, default=0.03)
    p.add_argument('--bias-alpha', type=float, default=0.005)
    p.add_argument('--bias-seed-count', type=int, default=20)
    p.add_argument('--contact-force-threshold', type=float, default=2.0)
    p.add_argument('--contact-conf-threshold', type=float, default=0.55)
    p.add_argument('--kf-q', type=float, default=1e-4)
    p.add_argument('--kf-r', type=float, default=5e-3)

    p.add_argument('--closed-position', type=float, default=0.0)
    p.add_argument('--open-position', type=float, default=1.0)
    p.add_argument('--release-onset', type=float, default=0.45)
    p.add_argument('--min-release-duration', type=float, default=0.25)
    p.add_argument('--max-release-duration', type=float, default=1.2)

    p.add_argument('--rate-hz', type=float, default=50.0)
    return p


def main() -> int:
    args = build_parser().parse_args()
    node = HandoverPolicyNode(args)

    node.start()
    period = 1.0 / max(args.rate_hz, 1.0)

    try:
        while node.client.is_connected:
            node.step()
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()

    print('\nStopped.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
