"""Render a side-by-side demo video of one faulty arm: trusting the sensor vs Tabby Senses.

The solid arm is the real robot. The translucent blue "ghost" is where the
controller *believes* the arm is, from its encoder readings. When a sensor
lies, the ghost and the real arm split apart. The status strip shows each
joint: green = primary encoder, amber = switched to backup, red ring = fault.

Usage (no API calls: TabPFN decisions come from the recorded run):
  python scripts/render_demo.py --probs results/probs_tabpfn.npz --episode 7
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from tabby_senses.detectors import Replay  # noqa: E402
from tabby_senses.scene import PARCEL_HALF, SHORT_NAMES, TCP_OFFSET, load_model, tool_site_id  # noqa: E402
from tabby_senses.sim import HOLD_S, MOVE_S, make_episodes, run  # noqa: E402

W, H = 640, 480
FPS = 25
RENDER_EVERY = 20  # physics steps per frame (2 ms each -> 25 fps)


def _font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _add_box(scene, pos, mat, size, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.asarray(size, float), np.asarray(pos, float),
                        np.asarray(mat, float).reshape(9), np.asarray(rgba, np.float32))
    scene.ngeom += 1


def _add_ghost(model, ghost, scene, opt):
    n0 = scene.ngeom
    mujoco.mjv_addGeoms(model, ghost, opt, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
    for k in range(n0, scene.ngeom):
        scene.geoms[k].rgba[:] = (0.35, 0.6, 1.0, 0.28)
        scene.geoms[k].emission = 0.3


def render_panel(model, renderer, cam, opt, data, ghost, spots, k_target, show_ghost):
    for t in range(len(spots)):
        model.body(f"target{t}").mocapid  # noqa: B018
    for t, p in enumerate(spots):
        mid = model.body(f"target{t}").mocapid[0]
        data.mocap_pos[mid] = p if t == k_target else (0, 0, -1)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam, scene_option=opt)
    sid = tool_site_id(model)
    rot = data.site_xmat[sid].reshape(3, 3)
    pos = data.site_xpos[sid] + rot @ TCP_OFFSET
    _add_box(renderer.scene, pos, rot, (PARCEL_HALF, 0.05, 0.04), (0.85, 0.55, 0.25, 1.0))
    if show_ghost:
        _add_ghost(model, ghost, renderer.scene, opt)
    return renderer.render()


def overlay(img, title, subtitle, joints_backup, fault_joint, fault_on, err_mm, flash):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, 0, W, 58], fill=(10, 14, 22, 190))
    dr.text((14, 8), title, font=_font(22), fill=(255, 255, 255))
    dr.text((14, 34), subtitle, font=_font(15), fill=(190, 205, 225))
    y0 = H - 70
    dr.rectangle([0, y0, W, H], fill=(10, 14, 22, 190))
    for j, name in enumerate(SHORT_NAMES):
        x = 14 + j * 74
        col = (240, 170, 40) if joints_backup[j] else (70, 200, 110)
        dr.rounded_rectangle([x, y0 + 10, x + 66, y0 + 34], radius=6, fill=col)
        if fault_on and j == fault_joint:
            dr.rounded_rectangle([x - 3, y0 + 7, x + 69, y0 + 37], radius=8, outline=(255, 60, 60), width=3)
        dr.text((x + 6, y0 + 13), name, font=_font(14), fill=(10, 14, 22))
        dr.text((x + 6, y0 + 40), "backup" if joints_backup[j] else "primary", font=_font(12),
                fill=(220, 220, 220))
    col = (255, 90, 90) if err_mm > 10 else (240, 200, 60) if err_mm > 1 else (120, 230, 140)
    dr.text((W - 250, 70), f"parcel off by {err_mm:7.1f} mm", font=_font(16), fill=col)
    if flash:
        dr.rectangle([0, 58, W, 64], fill=(240, 170, 40, 255))
    return np.array(im)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probs", type=Path, required=True, help="recorded detector probabilities")
    ap.add_argument("--label", default="Tabby Senses (TabPFN)")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--tick-steps", type=int, default=50)
    ap.add_argument("--confirm", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("media/demo.mp4"))
    ap.add_argument("--gif", type=Path, default=None)
    ap.add_argument("--stills", type=Path, default=None, help="folder for a few PNG stills")
    args = ap.parse_args()

    eps = make_episodes(args.episodes, seed=args.seed)
    ep = eps[args.episode]
    probs = np.load(args.probs)["probs"]
    i = args.episode
    replay = Replay([p[i * 6:(i + 1) * 6] for p in probs])
    left = run([ep], mode="primary", log_qpos_every=RENDER_EVERY)
    right = run([ep], mode="detector", detector=replay, tick_steps=args.tick_steps,
                confirm=args.confirm, log_qpos_every=RENDER_EVERY)

    model = load_model()
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0.45, 0.0, 0.3)
    cam.distance, cam.azimuth, cam.elevation = 1.6, 30.0, -22.0
    opt = mujoco.MjvOption()
    data = mujoco.MjData(model)
    ghost = mujoco.MjData(model)

    seg = MOVE_S + HOLD_S
    frames = []
    f = ep.fault
    sw = right.switch_t[0]
    n_frames = left.qpos_log.shape[1]
    sid = tool_site_id(model)
    from tabby_senses.ik import parcel_targets
    from tabby_senses.sim import plan_joints

    plan = plan_joints(model, ep.spots)
    goals = [parcel_targets(model, q) for q in plan]
    from tabby_senses.scene import parcel_points

    for k in range(n_frames):
        t = k * RENDER_EVERY * 0.002
        kt = min(int(t // seg), len(ep.spots) - 1)
        panels = []
        for res, title in ((left, "Trusting the encoder"), (right, args.label)):
            data.qpos[:] = res.qpos_log[0, k]
            ghost.qpos[:] = res.meas_log[0, k]
            mujoco.mj_forward(model, ghost)
            img = render_panel(model, renderer, cam, opt, data, ghost, ep.spots, kt, True)
            err = np.linalg.norm(parcel_points(data, sid) - goals[kt], axis=1).mean() * 1000
            on = f.active(t)
            if on:
                sub = f"{f.kind} fault on {SHORT_NAMES[f.joint]} encoder"
            else:
                sub = "all encoders healthy"
            flash = res is right and any(abs(t - s) < 0.25 for s in sw if np.isfinite(s))
            img = overlay(img, title, sub, res.backup_log[0, k], f.joint, on, err, flash)
            panels.append(img)
        frame = np.concatenate([panels[0], np.full((H, 6, 3), 20, np.uint8), panels[1]], axis=1)
        frames.append(frame)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(args.out, frames, fps=FPS, codec="libx264", quality=7, macro_block_size=1)
    print("wrote", args.out, len(frames), "frames")
    if args.stills:
        args.stills.mkdir(parents=True, exist_ok=True)
        for k in np.linspace(0, len(frames) - 1, 6).astype(int):
            Image.fromarray(frames[k]).save(args.stills / f"frame_{k:04d}.png")
    if args.gif:
        small = [np.array(Image.fromarray(fr).resize((fr.shape[1] // 2, fr.shape[0] // 2))) for fr in frames[::2]]
        imageio.mimwrite(args.gif, small, duration=1000 * 2 / FPS, loop=0)
        print("wrote", args.gif)


if __name__ == "__main__":
    main()
