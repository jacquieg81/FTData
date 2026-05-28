#!/usr/bin/env python3
"""Collect a 10-second average wrench bias from /ft_data.

Run this, keep the sensor quiet for 10 seconds, then copy the printed
bias values into your controller code.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import numpy as np
import roslibpy


@dataclass
class WrenchSample:
    force: np.ndarray
    torque: np.ndarray

    @property
    def vector(self) -> np.ndarray:
        return np.hstack((self.force, self.torque))


class BiasSeeder:
    def __init__(self, host: str = "localhost", port: int = 9090, duration_s: float = 10.0):
        self.host = host
        self.port = port
        self.client = roslibpy.Ros(host=host, port=port)
        self.topic = roslibpy.Topic(self.client, "/ft_data", "geometry_msgs/WrenchStamped")
        self.duration_s = float(duration_s)
        self.samples: list[np.ndarray] = []
        self.start_t: float | None = None
        self.last_print_t: float = 0.0

    def start(self) -> None:
        print(f"Connecting to rosbridge at {self.host}:{self.port}...")
        self.client.run()
        if not self.client.is_connected:
            raise RuntimeError("Failed to connect to rosbridge.")

        print(f"Collecting /ft_data samples for {self.duration_s:.1f} seconds...")
        self.start_t = time.time()
        self.topic.subscribe(self._callback)

        try:
            while self.client.is_connected:
                time.sleep(0.05)
                if self.start_t is not None and (time.time() - self.start_t) >= self.duration_s:
                    break
        except KeyboardInterrupt:
            print("\nInterrupted early; printing partial average.")
        finally:
            try:
                self.topic.unsubscribe()
            except Exception:
                pass
            try:
                self.client.terminate()
            except Exception:
                pass

        self._print_bias()

    def _callback(self, message: dict) -> None:
        try:
            force = message["wrench"]["force"]
            torque = message["wrench"]["torque"]
        except Exception:
            wrench = message.get("wrench", {})
            force = wrench.get("force", {"x": 0.0, "y": 0.0, "z": 0.0})
            torque = wrench.get("torque", {"x": 0.0, "y": 0.0, "z": 0.0})

        sample = np.array(
            [
                float(force["x"]),
                float(force["y"]),
                float(force["z"]),
                float(torque["x"]),
                float(torque["y"]),
                float(torque["z"]),
            ],
            dtype=float,
        )
        self.samples.append(sample)

        now = time.time()
        if now - self.last_print_t >= 1.0:
            self.last_print_t = now
            elapsed = 0.0 if self.start_t is None else now - self.start_t
            print(f"Collected {len(self.samples)} samples after {elapsed:.1f}s...", end="\r")
            sys.stdout.flush()

    def _print_bias(self) -> None:
        if not self.samples:
            print("No samples collected; cannot compute bias.")
            return

        mat = np.vstack(self.samples)
        mean = np.mean(mat, axis=0)
        std = np.std(mat, axis=0)

        print("\n\nAverage bias over collection window:")
        print("  force  = [fx, fy, fz]")
        print("  torque = [tx, ty, tz]")
        print()
        print("Paste-ready Python dict:")
        print(
            "bias = {"
            f"'fx': {mean[0]: .6f}, 'fy': {mean[1]: .6f}, 'fz': {mean[2]: .6f}, "
            f"'tx': {mean[3]: .6f}, 'ty': {mean[4]: .6f}, 'tz': {mean[5]: .6f}"
            "}"
        )
        print()
        print("Mean wrench vector [fx, fy, fz, tx, ty, tz]:")
        print(np.array2string(mean, precision=6, separator=", "))
        print("Std-dev over window:")
        print(np.array2string(std, precision=6, separator=", "))


def main() -> int:
    seeder = BiasSeeder(duration_s=10.0)
    seeder.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
