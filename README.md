# Tabby Senses

**TabPFN watches a robot arm's joint encoders and swaps a lying sensor for its backup before the parcel lands.**

Advent of TabPFN-4, Door 17: *Give Tabby Limbs*. A real robot model (the UR5e from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)) places parcels on Pine's shelf. Every 0.1 s one TabPFN call scores all six joints, and a joint it flags twice in a row is switched to its backup encoder.

![Stuck base encoder: trusting it vs Tabby Senses](media/stuck_pan.gif)

*Left: the pan encoder freezes at 2.9 s and the arm, trusting it, swings off the shelf. Right: TabPFN swaps that joint to its backup 0.6 s later and keeps placing parcels. The translucent blue "ghost" is where the controller believes the arm is.*

Full explainer video (53 s): [watch it in the browser](https://himanshu748.github.io/tabpfn-workshop/tabby-senses/) or download [`media/tabby_senses.mp4`](media/tabby_senses.mp4)

[![ci](https://github.com/himanshu748/tabby-senses/actions/workflows/ci.yml/badge.svg)](https://github.com/himanshu748/tabby-senses/actions/workflows/ci.yml)

## Headline numbers (measured, all in `results/`)

| | Trust the encoder | Residual threshold | Random forest | LightGBM | **TabPFN** | Oracle (instant swap) |
|---|---:|---:|---:|---:|---:|---:|
| **Slow creep** (30 arms): median time to swap | never | 2.14 s | 1.56 s | 1.01 s | **0.35 s** | 0 s |
| Slow creep: parcels within 1 mm | 54% | 90% | 90% | 87% | **96%** | 95% |
| **Mixed faults** (40 arms): faults caught | 0 / 31 | 31 / 31 | 31 / 31 | 31 / 31 | **31 / 31** | 31 / 31 |
| Mixed faults: median time to swap | never | 0.23 s | 0.20 s | 0.21 s | **0.18 s** | 0 s |
| Mixed faults: parcels off by more than 5 cm | 58 | 0 | 0 | 0 | **0** | 0 |
| Few-shot: F1 with only **32** logged rows | | 0.969 | 0.852 | 0.895 | **0.976** | |

![Results](media/results.png)

## Why Pine wants this

Pine's loading robots close their control loop on joint encoders. When an encoder lies (a loose coupling creeping, a slipped count ring, a frozen reading, interference from a nearby motor), the controller drives the *real* arm wherever it needs to make the *reading* look right. Parcels land off their marks, or the arm swings into the shelf.

Each joint also has a backup: the motor-side encoder, read through the gearbox. It never fails here, but gearbox **backlash** and **twist under load** make it a few millimetres less accurate. So you want to stay on the primary while it is healthy and swap the moment it is not. Telling a small creep apart from ordinary backlash is exactly where a fixed threshold is slow.

## How it works

```mermaid
flowchart LR
  A[UR5e in MuJoCo<br/>torque control at 500 Hz] --> B[Primary encoder<br/>+ fault]
  A --> C[Backup encoder<br/>backlash + gear twist]
  B --> D[0.5 s history per joint<br/>14 features]
  C --> D
  D -->|every 0.1 s: one call, 6 rows per arm| E[TabPFN<br/>1,024 labelled rows in context]
  E -->|P fault >= 0.5 twice in a row| F[Swap that joint<br/>to its backup]
  F --> A
```

- **Robot.** Menagerie's UR5e ships with position servos that read the true joint angle inside the physics engine, so a sensor fault could never hurt it. `tabby_senses/scene.py` turns every actuator into a plain torque motor. `tabby_senses/sim.py` closes the loop with PD control plus gravity compensation on the **measured** angles.
- **Job.** 8 drop spots on the shelf per run: 1.0 s minimum-jerk move, 0.6 s hold. Placement error is the mean distance of the two ends of a 20 cm parcel from where they should be, so a wrist fault that only twists the parcel still counts.
- **Sensors** (`tabby_senses/sensors.py`). The primary has 0.1 mrad noise. The backup carries backlash (3 to 4 mrad, sign flips with torque) and compliance (torque / stiffness), and each arm's gearbox is off from the datasheet by up to 35%.
- **Faults on the primary**, one joint, starting at a random time: `drift` (2 to 30 mrad/s), `offset` (3 to 50 mrad), `stuck`, `noise` (2 to 20 mrad). 25% of arms stay healthy, so false alarms cost something.
- **Detector input** (`tabby_senses/features.py`). One row per joint per tick: the primary minus backup residual over 0.1 s and 0.5 s, its spread and slope, commanded torque (which explains backlash), primary jumps and spread, primary, backup and planned velocities, and tracking error. 14 columns, with the joint index as a categorical feature.
- **TabPFN in the loop** (`tabby_senses/detectors.py`). The 1,024 context rows are drawn from 120 logged runs of arms that trusted their primaries. They are uploaded once (`fit_mode="fit_with_cache"`). Every 0.1 s of sim time, all arms × 6 joints go out in **one** `predict_proba` call (the duckpfn trick from the starter kit). No training, no tuning, no threshold search.
- **Baselines** get the same 1,024 rows: a residual threshold (two thresholds tuned on those rows for best F1), LightGBM (300 trees; the rows-per-leaf minimum scales as n/16 between 2 and 20, because LightGBM's default of 20 cannot split a 32-row context at all), a random forest (500 trees) and a logistic regression. Plus three references: trust the primary, always run on backups, and an oracle that swaps the faulty joint the instant its fault starts.

## Results

Full tables are in [`results/summary.md`](results/summary.md) and per-arm detail is in `results/closed_loop_*.json`.

**Slow creep** (30 arms, a 1 to 6 mrad/s drift on one joint in 22 of them). This is the case that matters for parcels: a creep looks like backlash at first, and every second it goes unnoticed the parcel lands further off. TabPFN swaps a median **0.35 s** after the creep starts, against 2.14 s for the threshold, 1.56 s for the random forest and 1.01 s for LightGBM. It places **95.8%** of parcels within 1 mm, which matches the instant-swap oracle (95.4%), with **no wrong swaps**.

![Slow creep on the elbow](media/elbow_creep.gif)

*Same elbow creep, three controllers. TabPFN swaps after 0.37 s, the threshold after 3.5 s. Meanwhile the threshold's arm places two parcels 2.7 and 7.2 mm off.*

**Mixed faults** (40 arms, all four fault types). The threshold, random forest, LightGBM and TabPFN all catch all 31 faults, and TabPFN is the fastest (median 0.18 s). Trusting the encoder leaves 58 parcels more than 5 cm off; with any of those four there are none. In this set the mean placement error of TabPFN (1.53 mm) is no better than the random forest (1.16 mm), LightGBM (1.19 mm), the threshold (1.40 mm) or the oracle (1.25 mm). Once every fault is caught within a fraction of a second, what is left is the backup encoder's own gearbox error, which depends on the arm. TabPFN also made one wrong swap (arm 38, a noisy lift encoder, where it also swapped the elbow).

**Few-shot** (offline). This scores how many logged rows each detector needs, on 3,000 rows from 30 arms none of them saw, averaged over 3 draws of the context. TabPFN reaches F1 **0.976 with just 32 rows** and 0.988 with 64. With 32 rows LightGBM gets 0.895 and the random forest 0.852, and they need roughly 256 rows to come within 0.02 of TabPFN. The hand-tuned threshold is strong from the start (0.969) but stays flat around 0.95 to 0.97. That is Pine's real situation with a new arm and a handful of fault logs. Logistic regression stays near 0.5 at every size, because a linear model on signed residuals cannot express "too far in either direction".

![Few-shot](media/few_shot.png)

| Logged rows | TabPFN | LightGBM | Random forest | Residual threshold | Logistic regression |
|---:|---:|---:|---:|---:|---:|
| 32 | **0.976** | 0.895 | 0.852 | 0.969 | 0.492 |
| 64 | **0.988** | 0.936 | 0.918 | 0.951 | 0.473 |
| 128 | **0.984** | 0.946 | 0.970 | 0.958 | 0.522 |
| 256 | **0.992** | 0.974 | 0.979 | 0.965 | 0.490 |
| 1024 | **0.996** | 0.989 | 0.987 | 0.957 | 0.487 |

## Honest limits

- **Simulation only.** No hardware. The faults and gearbox model are simple and written by hand.
- **Latency.** The API calls averaged 0.42 s (mixed) and 0.35 s (creep) for all arms at once, while the sim ticks every 0.1 s. Physics time waits for the detector, so the timings above are in sim time. On a real arm you would run the open TabPFN weights next to the controller (the starter kit reports about 10 ms per step on a T4), or tick every 0.5 s.
- **The swap is only as good as the backup.** After a swap, placement error comes from gearbox backlash, which is why the mixed-fault means sit near the oracle and not near a healthy arm (0.03 mm).
- **Labels.** A row counts as faulty from the moment its fault starts, even when the fault is still too small to see, so early creep rows are hard for every detector.
- **One draw per closed-loop run.** Each closed-loop number comes from one context draw and one set of arms (seeds 200 and 400). The few-shot study uses 3 draws.

## Rerun it

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python scripts/collect.py                       # 120 logged runs -> data/train_rows.npz (free, ~35 s)
python scripts/evaluate.py threshold            # baselines are free
python scripts/evaluate.py lightgbm
python scripts/evaluate.py random_forest
python scripts/evaluate.py oracle
python scripts/evaluate.py tabpfn --estimate-only   # asks the API for a quote, spends nothing
python scripts/evaluate.py tabpfn               # needs TABPFN_TOKEN (about 1.25M tokens)
python scripts/evaluate.py tabpfn --scenario creep --episodes 30 --seed 400 --tag creep
python scripts/sample_efficiency.py tabpfn,lightgbm,random_forest,logistic,threshold
python scripts/summarize.py                     # tables + figures
```

**No token? Replay.** Every TabPFN decision from the committed runs is saved in `results/probs_tabpfn*.npz`. `python scripts/evaluate.py replay --replay-from results/probs_tabpfn.npz` re-runs the whole closed loop on those decisions and reproduces the committed numbers exactly. The videos are built the same way:

```bash
python scripts/render_demo.py --episode 20 \
  --panel "primary:Trusting the encoder" \
  --panel "replay:results/probs_tabpfn.npz:Tabby Senses (TabPFN)" --out media/stuck_pan.mp4
python scripts/make_video.py
```

Paid runs in this repo go through `.github/workflows/tabpfn-run.yml`: push a `.github/run-request.json` and the workflow logs API usage before and after, quotes the run, refuses if the quote is over the cap, and commits the results back. Token use for everything above: 1.25M (mixed), 1.25M (creep), 0.22M (few-shot), plus 0.61M on a first run that stopped at the API's 60 calls per minute limit (log kept in `results/failed_run_2026-12-18_rate_limit.jsonl`; the client now spaces calls and retries).

## Layout

```
tabby_senses/  scene.py (UR5e -> torque motors, parcel)  sensors.py (encoders, faults)
               sim.py (lockstep arms, controller, detector loop)  features.py  detectors.py  metrics.py  ik.py
scripts/       collect.py  evaluate.py  sample_efficiency.py  summarize.py  render_demo.py  make_video.py  usage.py
results/       closed_loop_*.json  probs_*.npz  sample_efficiency.json  summary.md  usage logs
media/         stuck_pan.*  elbow_creep.*  results.png  few_shot.png  tabby_senses.mp4
tests/         pytest suite (CI)
```

## Credits

- UR5e model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`assets/universal_robots_ur5e`, BSD-3-Clause, see its LICENSE).
- [TabPFN](https://github.com/PriorLabs/TabPFN) by Prior Labs, used through `tabpfn-client`.
- The one-call-per-tick table layout comes from [duckpfn](https://github.com/nikikilbertus/duckpfn), as suggested in the Door 17 starter kit.

Code: Apache-2.0.
