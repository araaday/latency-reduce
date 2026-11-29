"""MuJoCo runner for latency-reduction tests with a graspable 30mm wooden block.

Reuses `examples/mujoco_sim` without modifying it, adding:
- A graspable 30mm wooden cube at `--block-x` / `--block-y` (meters)
- A tiny HTTP helper on `--control-port` (optional) so we can teleport the block
  between spots without restarting MuJoCo!
"""

import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cyclopts
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "examples" / "mujoco_sim"))

from arm_config import load_station_arms  # noqa: E402
from camera_server import CAMERA_SOCKET_NAME, CameraServer  # noqa: E402
from mujoco_runtime import mujoco  # noqa: E402
from scene import (  # noqa: E402
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    build_scene,
    command_delay_seconds,
    overview_camera,
    scene_name,
)
from settings import MujocoSettings  # noqa: E402
from sim_plant import PlantArm, serve_plants  # noqa: E402

ENV_XML = Path(__file__).with_name("environment.xml")

app = cyclopts.App(help="Run SO-101 MuJoCo sim with a graspable wooden block.")


@app.default
def main(
    socket_directory: Path,
    *,
    block_x: float = 0.22,
    block_y: float = 0.02,
    control_port: int = 8798,
    timestep_seconds: float | None = None,
) -> None:
    configs = load_station_arms(socket_directory)
    settings = (
        MujocoSettings(environment=ENV_XML)
        if timestep_seconds is None
        else MujocoSettings(environment=ENV_XML, timestep_seconds=timestep_seconds)
    )
    model, data = build_scene(configs, settings)

    # Locate the wooden block freejoint qpos address so we can place/teleport it cleanly
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wooden_block_free")
    qpos_adr = int(model.jnt_qposadr[joint_id])
    qvel_adr = int(model.jnt_dofadr[joint_id])

    pending_teleport: list[tuple[float, float]] = [(block_x, block_y)]
    lock = threading.Lock()

    def apply_pending_teleport() -> None:
        with lock:
            if not pending_teleport:
                return
            bx, by = pending_teleport.pop()
            pending_teleport.clear()
        data.qpos[qpos_adr : qpos_adr + 7] = [bx, by, 0.0155, 1.0, 0.0, 0.0, 0.0]
        data.qvel[qvel_adr : qvel_adr + 6] = 0.0
        mujoco.mj_forward(model, data)

    apply_pending_teleport()

    # Tiny local HTTP control server to teleport the block between tests:
    #   POST http://127.0.0.1:8798/block {"x_mm": 220, "y_mm": -35}
    class ControlHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            pos = data.qpos[qpos_adr : qpos_adr + 3].tolist()
            body = json.dumps(
                {
                    "block_position_mm": [round(p * 1000, 1) for p in pos],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            x_mm = float(payload.get("x_mm", 220))
            y_mm = float(payload.get("y_mm", 0))
            with lock:
                pending_teleport.append((x_mm / 1000.0, y_mm / 1000.0))
            body = json.dumps({"ok": True, "x_mm": x_mm, "y_mm": y_mm}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    ctrl_server = HTTPServer(("127.0.0.1", control_port), ControlHandler)
    ctrl_thread = threading.Thread(target=ctrl_server.serve_forever, daemon=True)
    ctrl_thread.start()

    renderer: mujoco.Renderer | None = None
    wrist_cameras = {
        WRIST_CAMERA_NAME
        if len(configs) == 1
        else scene_name(arm, WRIST_CAMERA_NAME): scene_name(arm, WRIST_CAMERA_NAME)
        for arm in configs
    }
    # High front-diagonal 3/4 view (opposite the arm base so arm never blocks the cube!)
    ov = overview_camera(configs)
    ov.azimuth = 215.0
    ov.elevation = -42.0
    ov.distance = 0.56
    ov.lookat[:] = [0.21, 0.0, 0.03]

    camera_views: dict[str, mujoco.MjvCamera | str] = {
        "overview": ov,
        **wrist_cameras,
    }

    def render(camera: str) -> bytes:
        nonlocal renderer
        if renderer is None:
            renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH)
        renderer.update_scene(data, camera=camera_views[camera])
        encoded = io.BytesIO()
        Image.fromarray(renderer.render()).save(encoded, format="JPEG", quality=85)
        return encoded.getvalue()

    cameras = CameraServer(
        socket_directory / CAMERA_SOCKET_NAME,
        sorted(camera_views),
        render,
    )
    arms = {}
    for arm, config in configs.items():
        if config.sim_plant is None:
            raise ValueError(f"{arm}: station did not configure a simulator plant")
        scene_joints = [scene_name(arm, name) for name in config.station.joint_names]
        gripper = (
            scene_name(arm, settings.gripper_joint)
            if config.simulation_model.gripper_force_fraction is not None
            else None
        )
        arms[arm] = PlantArm(
            joint_names=scene_joints,
            controller_joint_names=config.driven_joints,
            actuator_names=scene_joints,
            gripper_joint=gripper,
            gripper_actuator=gripper,
            effort_per_newton_metre=config.simulation_model.effort_per_newton_metre(
                settings.rated_actuator_force
            ),
            command_delay_seconds=command_delay_seconds(model, arm),
            step_timeout_seconds=config.sim_plant.reply_timeout_seconds,
        )

    def after_step() -> None:
        apply_pending_teleport()
        cameras.serve_pending()

    try:
        serve_plants(model, data, arms, socket_directory, after_step=after_step)
    finally:
        ctrl_server.shutdown()
        cameras.close()
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    app()
