# Trained policies

Two GRU actors for the six-accelerator platform of this repository: hidden size 192, one layer, and for every
sub-job one temporal priority plus six accelerator scores. Both were trained with the unmodified code of this
repository (commit `faabb41`) on the four DNN profiles in `data/`.

| File | Setting | Inputs per sub-job | sha256 |
|---|---|---|---|
| `retnas_actor.pth` | HRT tasks + SRT requests (RETNAS) | 11: ten features + HRT flag | `018b41e82069d0a13cb7770d337d40afa6a9bb2f2cdb168c8f1bf4e76214abad` |
| `relmas_actor.pth` | SRT requests only (RELMAS-style) | 10 | `04d50ff86e5427cda9d5607a0f7afb3a1ed3c71fc99f4f295be4aa6e8a2de13d` |

Each file is a plain PyTorch `state_dict` of CPU tensors:
`torch.load(path, map_location="cpu", weights_only=True)`.

**These are not the checkpoints behind the figures of the RTNS 2026 paper.** They were trained for this release
and for the hands-on notebook (`notebooks/RETNAS_hands_on.ipynb`), which loads them by default. A policy belongs
to the setting it was trained in: do not use `retnas_actor.pth` without HRT tasks, nor `relmas_actor.pth` with
them.

## Training

Both runs use `configs/train_scheduler.yaml` with `dscale: 40000000` and `num_episodes: 3000` (250 scheduling
periods per episode, seed 44). Each took between two and three hours on one workstation.

- **`relmas_actor.pth`**: nothing else changed in the configuration. The command line refuses `hrt: false`, so
  the HRT part is switched off in memory. The file is the final actor (`actor_last.pth`) after 3,000 episodes.

  ```python
  from retnas.retnas import load_config
  from retnas.training_par import train

  if __name__ == "__main__":
      config = load_config("my_training_config.yaml")
      config.hrt = False            # SRT requests only: no HRT tasks, no HRT flag in the state
      config.hrt_customers = []
      train(config)
  ```

- **`retnas_actor.pth`**: `hrt_customers` is the task set of the notebook, AlexNet every 100 ms (deadline
  100 ms) and YOLOv2 every 200 ms (deadline 150 ms), i.e. `[[0, 0, 100000000, 100000000], [1, 7, 200000000,
  150000000]]`, with the EDF reference built for it (`retnas <reference config> --compute-wcet
  --reference-method edf`), then `retnas <training config>`. The file is the actor after 2,103 episodes:
  snapshots of the run were compared on held-out seeds and this one was the best. The final actor of the run
  was about five points lower.

DDPG training is not reproducible bit by bit: a new run gives a policy of similar quality, not these weights.

## Use

RETNAS, with certification and fallback (the workflow of the main README):

```bash
retnas configs/reference.yaml --compute-wcet --reference-method edf
retnas configs/deployment.yaml --test --model checkpoints/retnas_actor.pth
```

SRT requests only:

```python
from retnas.retnas import load_config
from retnas.testing import test

config = load_config("configs/deployment.yaml", {"test_model_path": "checkpoints/relmas_actor.pth",
                                                 "dscale": 40_000_000})
config.hrt = False
config.hrt_customers = []
test(config)
```

## Expected numbers

Measured with the commands above over 10,000 scheduling periods (seed 44). `dscale` sets the SRT load:
the mean time between two requests is `dscale / 4`. The value in `configs/deployment.yaml` is 10 ms, an
overload for these four DNNs; the policies were trained at 40 ms.

SRT hit ratio in %, fallback rate in parentheses. HRT deadline misses: **0 in every certified run**.

| Run | `dscale` 40 ms | 20 ms | 10 ms |
|---|---|---|---|
| `retnas_actor.pth`, the two HRT tasks it was trained with | **85.5** (0.9) | **68.1** (2.4) | **44.4** (5.0) |
| best classical rule there, SJF | 57.8 (5.9) | 41.8 (9.4) | 28.8 (14.2) |
| `retnas_actor.pth`, the six HRT tasks of `configs/deployment.yaml` | **66.4** (11.7) | **48.1** (19.9) | **30.9** (29.3) |
| best classical rule there, SJF | 42.6 (20.5) | 27.9 (32.8) | 18.8 (41.3) |
| `relmas_actor.pth`, SRT requests only | **87.8** | **61.9** | 32.3 |
| best classical rule there, SJF | 69.7 | 49.8 | 33.7 |

With the helpers of the notebook (400 periods, five seeds pooled, arrival scale 40 ms, the two HRT tasks of the
notebook): `relmas_actor.pth` 88.9 % against 71.0 % for SJF and 46.6 % for EDF; `retnas_actor.pth` 86.2 % with
0.8 % of fallbacks against 59.2 % (5.9 %) for SJF and 54.3 % (3.1 %) for EDF.

## Limits

- Under overload (`dscale` 10 ms) the SRT-only policy is level with SJF, not better.
- The policies place about two thirds of the sub-jobs on the accelerator type that is fastest for that layer.
  The SRT-only policy uses all six accelerators. The RETNAS policy concentrates the work on the two large
  accelerators and one small Simba: at the training load the two small Eyeriss stay below 3 % of utilisation.
- With the six HRT tasks of `configs/deployment.yaml`, which the RETNAS policy never saw in training, the
  fallback rate is 12 % to 29 %: lower than for SJF or EDF, far from the near-zero rate reported in the paper.
- Without certification the RETNAS policy still misses HRT deadlines in some runs. The safety layer is what
  guarantees them.
