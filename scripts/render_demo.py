"""Render a side-by-side demo video of one faulty arm: trusting the sensor vs Tabby Senses.

The solid arm is the real robot. The translucent blue "ghost" is where the
controller *believes* the arm is, from its encoder readings. When a sensor
lies, the ghost and the real arm split apart. The status strip shows each
joint: green = primary encoder, amber = switched to backup, red ring = fault.

Usage (no API calls: TabPFN decisions come from the recorded run):
  python scripts/render_demo.py --episode 20 \
      --panel "primary:Trusting the encoder" \
      --panel "replay:results/probs_tabpfn.npz:Tabby Senses (TabPFN)"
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


def overlay(img, title, subtitle, joints_backup, fault_joint, fault_on, err_mm, flash, status=None):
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
    if status:
        dr.text((W - 250, 70), status, font=_font(16), fill=(200, 210, 225))
    else:
        col = (255, 90, 90) if err_mm > 10 else (240, 200, 60) if err_mm > 1 else (120, 230, 140)
        dr.text((W - 250, 70), f"parcel off by {err_mm:7.1f} mm", font=_font(16), fill=col)
    if flash:
        dr.rectangle([0, 58, W, 64], fill=(240, 170, 40, 255))
    return np.array(im)


def _panel_runs(panels, ep, i, tick_steps, confirm):
    out = []
    for spec in panels:
        kind, _, rest = spec.partition(":")
        if kind == "primary":
            out.append((rest or "Trusting the encoder", run([ep], mode="primary", log_qpos_every=RENDER_EVERY)))
        elif kind == "replay":
            path, _, label = rest.partition(":")
            probs = np.load(path)["probs"]
            rep = Replay([p[i * 6:(i + 1) * 6] for p in probs])
            out.append((label, run([ep], mode="detector", detector=rep, tick_steps=tick_steps, confirm=confirm,
                                   log_qpos_every=RENDER_EVERY)))
        else:
            raise SystemExit(f"bad panel {spec}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", action="append", required=True,
                    help="primary[:label] or replay:PROBS.npz:label (repeat for each panel)")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--scenario", default="mixed")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--tick-steps", type=int, default=50)
    ap.add_argument("--confirm", type=int, default=2)
    ap.add_argument("--start", type=float, default=0.0, help="first second to show")
    ap.add_argument("--end", type=float, default=None, help="last second to show")
    ap.add_argument("--out", type=Path, default=Path("media/demo.mp4"))
    ap.add_argument("--gif", type=Path, default=None)
    ap.add_argument("--stills", type=Path, default=None, help="folder for a few PNG stills")
    args = ap.parse_args()

    from tabby_senses.ik import parcel_targets
    from tabby_senses.scene import parcel_points
    from tabby_senses.sim import plan_joints

    eps = make_episodes(args.episodes, seed=args.seed, scenario=args.scenario)
    ep = eps[args.episode]
    runs = _panel_runs(args.panel, ep, args.episode, args.tick_steps, args.confirm)

    model = load_model()
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0.42, 0.0, 0.3)
    cam.distance, cam.azimuth, cam.elevation = 1.6, 30.0, -22.0
    opt = mujoco.MjvOption()
    data = mujoco.MjData(model)
    ghost = mujoco.MjData(model)
    sid = tool_site_id(model)
    plan = plan_joints(model, ep.spots)
    goals = [parcel_targets(model, q) for q in plan]

    seg = MOVE_S + HOLD_S
    f = ep.fault
    n_frames = runs[0][1].qpos_log.shape[1]
    dt_frame = RENDER_EVERY * 0.002
    k0 = int(args.start / dt_frame)
    k1 = n_frames if args.end is None else min(n_frames, int(args.end / dt_frame))
    frames = []
    for k in range(k0, k1):
        t = k * dt_frame
        kt = min(int(t // seg), len(ep.spots) - 1)
        panels = []
        for title, res in runs:
            data.qpos[:] = res.qpos_log[0, k]
            ghost.qpos[:] = res.meas_log[0, k]
            mujoco.mj_forward(model, ghost)
            img = render_panel(model, renderer, cam, opt, data, ghost, ep.spots, kt, True)
            err = np.linalg.norm(parcel_points(data, sid) - goals[kt], axis=1).mean() * 1000
            on = f.active(t)
            sub = f"t = {t:4.1f} s   " + (f"{f.kind} fault on {SHORT_NAMES[f.joint]} encoder" if on
                                          else "all encoders healthy")
            sw = res.switch_t[0]
            flash = any(0 <= t - s < 0.4 for s in sw if np.isfinite(s) and s > 0)
            moving = (t - kt * seg) < MOVE_S
            status = f"moving to spot {kt + 1} of {len(ep.spots)}" if moving else None
            img = overlay(img, title, sub, res.backup_log[0, k], f.joint, on, err, flash, status)
            panels.append(img)
        sep = np.full((H, 6, 3), 20, np.uint8)
        row = [panels[0]]
        for p in panels[1:]:
            row += [sep, p]
        frames.append(np.concatenate(row, axis=1))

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
