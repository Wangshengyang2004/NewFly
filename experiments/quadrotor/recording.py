# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton viewer and video output without ownership of simulation advancement."""

import shutil
import subprocess

import numpy as np
import warp as wp


class Recorder:
    """Own optional viewer and ffmpeg resources for one evaluation."""

    def __init__(self, args, environment):
        self.viewer = None
        self.video = None
        self.target_points = None
        self.target_colors = None
        self.closeup = args.closeup
        self.hide_trajectories = args.hide_trajectories
        if args.viewer != "none":
            if args.viewer == "gl" and args.headless:
                import pyglet

                # Select EGL before the renderer imports pyglet.graphics.
                pyglet.options["headless"] = True
            import newton.viewer  # noqa: PLC0415

            args.output.mkdir(parents=True, exist_ok=True)
            self.viewer = (
                newton.viewer.ViewerGL(width=960, height=640, headless=args.headless, num_frames=args.steps)
                if args.viewer == "gl"
                else newton.viewer.ViewerUSD(
                    str(args.output / "play.usda"), fps=round(1 / environment.solver.control_dt), num_frames=args.steps
                )
            )
            self.viewer.set_model(environment.model)
            if self.closeup:
                self.viewer.renderer.shadow_extents = 3.0
            if environment.navigation is not None:
                self.viewer.set_camera(pos=wp.vec3(30, 0, 72), pitch=-89, yaw=0)
            else:
                target = environment.target.reshape(-1, 3)[:1].detach()
                self.target_points = wp.from_torch(target.contiguous(), dtype=wp.vec3)
                self.target_colors = wp.array([(0.1, 1.0, 0.1)], dtype=wp.vec3, device=environment.model.device)
                camera_position = target[0].cpu().numpy() + np.array([3, -3, 1.5])
                self.viewer.set_camera(pos=wp.vec3(*camera_position), pitch=-19.47, yaw=135)
            if args.video is not None:
                executable = shutil.which("ffmpeg")
                if executable is None:
                    raise RuntimeError("Video recording requires the ffmpeg executable")
                args.video.parent.mkdir(parents=True, exist_ok=True)
                self.video = subprocess.Popen(
                    [
                        executable,
                        "-v",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "rgb24",
                        "-video_size",
                        "960x640",
                        "-framerate",
                        str(1 / environment.solver.control_dt),
                        "-i",
                        "pipe:0",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(args.video),
                    ],
                    stdin=subprocess.PIPE,
                )

    def is_running(self):
        """Return whether playback should continue."""
        return self.viewer is None or self.viewer.is_running()

    def record(self, environment, observation, states, step):
        """Read current state and observations to record one frame."""
        if self.viewer is not None:
            if self.closeup:
                position = environment.state[0, :3].detach().cpu().numpy() + np.array([0.45, -0.45, 0.35])
                self.viewer.set_camera(pos=wp.vec3(*position), pitch=-28.81, yaw=135)
            if self.target_points is not None:
                self.viewer.log_points(
                    "hover_target", self.target_points, radii=0.02 if self.closeup else 0.07, colors=self.target_colors
                )
            path = np.asarray(states)[..., :3]
            if len(path) > 1 and not self.hide_trajectories:
                self.viewer.log_lines(
                    "flight_paths",
                    wp.array(path[:-1].reshape(-1, 3), dtype=wp.vec3, device=environment.model.device),
                    wp.array(path[1:].reshape(-1, 3), dtype=wp.vec3, device=environment.model.device),
                    (1.0, 0.15, 0.1),
                )
            environment.render(self.viewer, (step + 1) * environment.solver.control_dt)
            if self.video is not None:
                frame = self.viewer.get_frame().numpy()
                if "depth" in observation:
                    depth = observation["depth"][0, 0].detach().cpu().numpy()
                    scale = 10 if environment.navigation is not None else 2
                    thumbnail = np.repeat(np.repeat(np.uint8(depth.clip(0, 1) * 255), scale, axis=0), scale, axis=1)
                    height, width = thumbnail.shape
                    frame[-height:, -width:] = thumbnail[:, :, None]
                self.video.stdin.write(frame.tobytes())

    def close(self):
        """Finalize video and release the viewer, including after evaluation failure."""
        try:
            if self.video is not None:
                self.video.stdin.close()
                try:
                    if self.video.wait(timeout=60):
                        raise RuntimeError("ffmpeg failed to encode the policy video")
                except subprocess.TimeoutExpired:
                    self.video.kill()
                    self.video.wait()
                    raise
        finally:
            if self.viewer is not None:
                self.viewer.close()
