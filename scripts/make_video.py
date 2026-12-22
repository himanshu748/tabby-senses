"""Stitch the explainer video: title, how it works, two clips, results, how to rerun."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FPS = 25
BG = (12, 16, 24)
INK = (240, 244, 250)
SUB = (160, 175, 195)
ACCENT = (240, 170, 40)
BLUE = (80, 160, 255)


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    p = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(p), size) if p.exists() else ImageFont.load_default()


def card(lines: list[tuple[str, int, tuple, bool]], image: Path | None = None) -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    y = 120 if image else 300
    for text, size, col, bold in lines:
        f = font(size, bold)
        w = dr.textlength(text, font=f)
        dr.text(((W - w) / 2, y), text, font=f, fill=col)
        y += int(size * 1.6)
    if image:
        pic = Image.open(image).convert("RGB")
        scale = min((W - 120) / pic.width, (H - y - 60) / pic.height)
        pic = pic.resize((int(pic.width * scale), int(pic.height * scale)))
        im.paste(pic, ((W - pic.width) // 2, y + 20))
    return np.array(im)


def hold(frame: np.ndarray, seconds: float) -> list[np.ndarray]:
    return [frame] * int(seconds * FPS)


def clip(path: Path, caption: str, sub: str) -> list[np.ndarray]:
    out = []
    for fr in imageio.get_reader(path):
        im = Image.new("RGB", (W, H), BG)
        pic = Image.fromarray(fr)
        scale = min((W - 60) / pic.width, (H - 260) / pic.height)
        pic = pic.resize((int(pic.width * scale), int(pic.height * scale)))
        im.paste(pic, ((W - pic.width) // 2, 200))
        dr = ImageDraw.Draw(im)
        dr.text((60, 50), caption, font=font(44, True), fill=INK)
        dr.text((60, 115), sub, font=font(28), fill=SUB)
        out.append(np.array(im))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("media/tabby_senses.mp4"))
    args = ap.parse_args()
    frames: list[np.ndarray] = []
    frames += hold(card([
        ("Tabby Senses", 96, INK, True),
        ("TabPFN watches a robot arm's joint sensors", 44, SUB, False),
        ("and swaps a lying encoder for its backup before the parcel lands", 44, SUB, False),
        ("", 30, SUB, False),
        ("Advent of TabPFN-4  ·  Door 17: Give Tabby Limbs", 34, ACCENT, False),
    ]), 4)
    frames += hold(card([
        ("How it works", 72, INK, True),
        ("A MuJoCo Menagerie UR5e arm places parcels on Pine's shelf, 8 drop spots per run", 34, SUB, False),
        ("Its controller closes the loop on measured joint angles: a bad encoder moves the real arm", 34, SUB, False),
        ("Each joint has a precise primary encoder and a safe backup with gearbox backlash", 34, SUB, False),
        ("Every 0.1 s, ONE TabPFN call scores every joint from 0.5 s of sensor history", 34, BLUE, True),
        ("2 flags in a row: that joint switches to its backup encoder", 34, SUB, False),
        ("Context: 1,024 labelled rows from 120 logged runs. No training, no tuning.", 34, SUB, False),
        ("Blue ghost = where the controller believes the arm is", 34, ACCENT, False),
    ]), 9)
    frames += clip(Path("media/stuck_pan.mp4"), "A stuck base encoder",
                   "The pan encoder freezes at 2.9 s. Trusting it, the arm swings off the shelf. "
                   "TabPFN swaps it out 0.6 s later.")
    frames += clip(Path("media/elbow_creep.mp4"), "A slow creep on the elbow",
                   "The elbow reading drifts 4 mrad/s, close to gearbox backlash. "
                   "TabPFN swaps after 0.37 s, the threshold after 3.5 s.")
    frames += hold(card([("Results", 64, INK, True),
                         ("Slow creep: TabPFN catches in 0.35 s (LightGBM 1.01 s, random forest 1.56 s, "
                          "threshold 2.14 s), 96% of parcels within 1 mm", 30, SUB, False),
                         ("Mixed faults: 31 of 31 caught, 0 parcels off by more than 5 cm "
                          "(trusting the encoder: 58)", 30, SUB, False)],
                        image=Path("media/results.png")), 9)
    frames += hold(card([("A new arm? 32 logged rows are enough", 56, INK, True),
                         ("F1 on 3,000 rows from unseen arms with 32 logged rows: TabPFN 0.976, threshold 0.969, "
                          "LightGBM 0.895, random forest 0.852", 30, SUB, False)],
                        image=Path("media/few_shot.png")), 6)
    frames += hold(card([
        ("Rerun it", 72, INK, True),
        ("pip install -r requirements.txt", 36, BLUE, False),
        ("python scripts/collect.py", 36, BLUE, False),
        ("python scripts/evaluate.py tabpfn        # needs TABPFN_TOKEN", 36, BLUE, False),
        ("python scripts/evaluate.py replay --replay-from results/probs_tabpfn.npz   # free", 36, BLUE, False),
        ("", 30, SUB, False),
        ("github.com/himanshu748/tabby-senses", 40, ACCENT, True),
    ]), 5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(args.out, frames, fps=FPS, codec="libx264", quality=7, macro_block_size=1)
    print("wrote", args.out, f"{len(frames) / FPS:.1f} s")


if __name__ == "__main__":
    main()
