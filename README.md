# robot-object-memory

**When should a robot stop believing that the mug is still on the table?**

A robot that remembers where it last saw things is useful until someone moves them. This is a small simulation study of that
moment: a camera patrols a room, objects are moved or taken away while it looks elsewhere, and every 5 seconds we ask where
each object is. Five simple memories answer from the same frames.

![What the robot sees: the room, depth, detected objects](media/robot-view.png)

## Result

![Share of right, wrong and don't-know answers](results/chart.png)

With a detector that misses 30% of objects, in runs of 2 seconds (40 episodes, 400 changes):

| memory | right | wrong place | don't know | said "it's gone" while it was there |
|---|---|---|---|---|
| now only | 22.3% | 0.0% | 77.7% | not meaningful |
| last seen, kept for ever | 79.6% | 20.0% | 0.5% | 0 times |
| forget after 30 s | 81.1% | 6.5% | 12.5% | 775 times |
| gone if not detected for 6 s in view | 84.8% | 12.0% | 3.2% | 30 times |
| **gone if the depth camera sees past its place** | **87.4%** | **8.5%** | 4.2% | 2 times |

1. **Looking through the empty spot helps, a little.** It was right 2.6 points more often than waiting for missed detections
   (95% interval 1.6 to 3.5) and gave 11.5 points fewer wrong answers than never forgetting (9.8 to 13.4).
2. **It depends on the robot knowing where it is.** With 2 cm and 0.5 degrees of pose error the two rules are level (+0.2,
   -0.9 to 1.2). With 5 cm and 1.5 degrees it is 7.6 points *worse* (6.2 to 9.2): the robot looks next to the mug, sees the
   wall, and decides the mug is gone (743 false alarms against 32).
3. **Most of the first gap was tuning.** With the same short patience for both rules the simple one was 6 points behind. Given its
   own best value on separate trial episodes, it closed most of the distance.

All five [predictions](PREDICTIONS.md) were committed before the scored run, and all five held.

## How it works

- `world.py`: a MuJoCo room with four tables, eight objects, two boxes that hide things, and a camera on a 40-second loop.
  Changes happen only out of view, and each one is logged.
- `memory.py`: the five rules, about 100 lines.
- `run.py`: turns masks and depth into 3D positions, feeds every memory the same frames, scores the answers.
- `tune.py`: picks patience and depth margin on seeds 1000-1009. Scored seeds are 0-39.

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python run.py play && .venv/bin/python run.py report     # about 5 minutes on an Apple M2
```

## Limits

- Simulation only, with no real robot. Object masks come from the simulator and misses are drawn at random; a real detector also
  confuses objects, which is not modelled here.
- Every object is unique, so there is no "which of the two mugs is this?" problem.
- Pose error is drawn fresh for every frame. Real drift is slow and consistent, which may be harder or easier.
- One room, one patrol path, tables only. Answers are scored by table, not by exact position.
- "Don't know" and "it's gone" are one answer in the code (`GONE`, no stored position). The "don't know" column counts
  checks where a memory gave no position while the object was on a table, whether it had never seen it or had decided it
  was gone. The robot cannot say "I am unsure". (Added 18 Dec 2026; no number changed.)

## Next

The same five rules on real robot recordings. The [EGG dataset](https://huggingface.co/datasets/phuoc101/EGG-Dataset) (Nguyen,
Verdoja and Kyrki, [Event-Grounding Graph](https://arxiv.org/abs/2510.18697), RA-L 2026) links objects to the events that change
them, which is the natural next question: not only "is it still there?" but "what happened to it?"

Built by Shivam Tiwari with an AI coding assistant. MIT licence.
