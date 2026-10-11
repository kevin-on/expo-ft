# EXPO-FT and Real-Time EXPO-FT

Code for the papers *"EXPO-FT: Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models"* and *"Reinforcement Learning for Real-Time Vision-Language-Action Policies"*.

EXPO-FT: **[Project Website](https://pd-perry.github.io/expo-ft)** | **[arXiv](https://arxiv.org/abs/2605.25477)**


Real-Time EXPO-FT: **[Project Website](https://pd-perry.github.io/real-time-expo-ft)** | **[arXiv](https://arxiv.org/abs/2609.18207)**

EXPO-FT is the original framework for sample-efficient RL finetuning for VLAs. Real-Time EXPO-FT finetunes real-time VLA policies for high-frequency control.

To determine which is best for your task, use the following criteria:
- If your forward pass time fits inside the control step or your environment is static, use [EXPO-FT](#running-expo-ft).
- If your forward pass does not fit inside a control step and your task needs the policy to be reactive to changes in the environment, use [Real-Time EXPO-FT](#running-real-time-expo-ft).


## Current multi-robot deployment

For this fork, use the single [experiment operations guide](docs/operations.md)
for SFT, Online FT and eval: shared environments, source deployment, SSH relay,
one/two-node GH200 learning, ILIAD inference, WS clients and Cube recording.
The workstation checkout is `/scr/kevinon/workspace/expo-ft-fork`, branch
`multi-robot`. Matching OpenPI is a separate checkout; DROID is separately managed.

[Robot configuration](docs/multi_robot.md), [split architecture](docs/split_training.md),
[distributed learner](docs/multinode_learner.md), [model configuration](docs/model_config.md)
and [test inventory](tests/README.md) describe implementation details.

## Overview and Code Structure

The system uses a **server-client architecture**: the **server (learner)** runs RL training with the VLA policy, while the **client (actor)** runs the DROID real-robot rollout environment and communicates over WebSocket.

```
train_pi_robo.py                # Server: synchronous RL finetuning loop
train_pi_robo_async.py          # Server: asynchronous RL finetuning loop (sampler + updater on separate GPUs)
train_offline_rtc.py            # Server: RTC-SFT base policy (action-prefix conditioning) for Real-Time EXPO-FT
eval_droid_policy.py            # Server: standalone policy evaluation

client/
  run_client.py                 # Client: environment rollout server (WebSocket)
  collect_data.py               # Client: demonstration data collection (spacemouse)
  envs/                         # Environment wrappers (DROID real robot)
  real_utils/                   # Success detectors, spacemouse, visualization

configs/
  task/                         # Task configs (pick, dynamic_pick, light2)
  model/                        # Algorithm configs
    expo_ft_pi_config.py        #   EXPOLearner
    dagger_pi_config.py         #   BCLearner
    realtime_expo_ft_pi_config.py  # RealTimeEXPOFTLearner (Real-Time EXPO-FT: real-time chunking + filtered backup)
    rtc_pi_config.py            #   RTCLearner (prefix-conditioned BC / RTC-SFT base policy)

expo_ft/
  agents/
    alg/                        # RL algorithms (Real-Time EXPO-FT, EXPO-FT, RTC-SFT, BC, base agent)
    vla/                        # VLA wrappers (pi0.5 integration)
  data/                         # Replay buffer, dataset loading, batch processor
  env/                          # Server-side env utilities (WebSocket client, dataset loading)
  networks/                     # Neural network components (encoders, critics, MLP)
  distributions/                # Action distributions (tanh normal)
  utils/                        # Logging, training utilities, augmentation, control-loop helpers (loop_utils.py)

scripts/                        # Shell scripts for launching experiments
  convert_droid_data_to_lerobot.py
  dynamic_pick/                 # Real-Time EXPO-FT example script set (dynamic pick task)
  pick/                         # EXPO-FT example script set (pick task)
```

## Use your own algorithm & VLA

You can plug in your own online fine-tuning algorithm by implementing it in `expo_ft/agents/alg`, following the learner API used by the existing agents such as `EXPOLearner`, `RealTimeEXPOFTLearner`, `RTCLearner` and `BCLearner`. Custom VLA backends can similarly be added in `expo_ft/agents/vla`, following the wrapper API used by the pi0.5 integration. After adding a new algorithm or VLA, expose it through the corresponding config in `configs/model/` so the training scripts can instantiate it.

## Running EXPO-FT

Follow [Experiment operations](docs/operations.md). It is the canonical setup
reference for data conversion, normalization, SFT, Online FT, eval and checkpoint
resume. The generic scripts' embedded historical paths are not current settings.

## Running Real-Time EXPO-FT

At a high control frequency, a VLA forward pass may not fit inside one control step. Real-Time EXPO-FT trains `RealTimeEXPOFTLearner` instead, which

- **performs slow VLA inference asynchronously** -- the next chunk is inferred on a background thread while the robot executes the last `--delay` actions of the current one, and it is inpainted on the executed action prefix so the two chunks join smoothly (RTC-SFT, [arXiv 2512.05964](https://arxiv.org/abs/2512.05964));
- **transforms actions with a fast, reactive edit policy at execution** -- a fast, reactive edit policy takes in the latest observation at the time of exection and predict edits on the VLA action candidates. 

`scripts/dynamic_pick/` is the complete example, on the dynamic pick task: pick up a cube that is dropped at a fresh position after every success. Its client and data steps mirror `scripts/pick/` -- the base policy, the control rate and the delay flags are what differ.

### How the control loop works

`AsyncChunkSampler` (`expo_ft/utils/loop_utils.py`) drives it, identically in the synchronous driver, the async driver and evaluation:

1. once exactly `delay` actions remain in the plan, `sample_pre_cache` starts on a background thread from the *current* observation;
2. the robot keeps executing those `delay` actions;
3. at the replan boundary `sample_actions` finishes the chunk, conditioned on the executed prefix.

`--delay=0` collapses this to a plain blocking `agent.sample_actions` at the boundary, i.e. same as [EXPO-FT](#running-expo-ft). If `replan_steps < delay`, more than one chunk would be in flight -- which the single-slot async path cannot represent -- so the sampler falls back to boundary-synchronous delayed inference reconstructed from the executed history (equivalent, just not overlapped). A human takeover discards the prefix and any in-flight inference.

### Flags

| flag | meaning |
| --- | --- |
| `--delay` | inference latency to hide, in env steps; `0 <= delay <= replan_steps`. Size it as `ceil(latency_ms * control_hz / 1000)`; the dynamic pick scripts use `5` at 30 Hz (~167 ms). |
| `--replan_steps` | action-chunk execution horizon (default 8). Keep SFT, RL and eval aligned. |
| `--sim_latency` | extra artificial inference latency in ms per `sample_actions` call; use it to charge a baseline the same latency budget. |
| `--config.filter_N` / `filter_n_edit` / `filter_temperature` | seed pool scored per backup sample, edit count used in the backup (`<0` = reuse `n_edit_samples`), and seed-selection temperature (`0` = argmax over `Q_f`). |
| `--config.filter_add_delayed_obs` | let `Q_f` also see the actor's delayed observation; only matters at `delay > 0`. |
| `--config.p1_max_delay` | offline RTC-SFT only: prefix length is drawn `d ~ Unif{0..p1_max_delay}` per example (`-1` = `replan_steps`). |

`--delay`, `--replan_steps` and `--sim_latency` exist on `train_pi_robo.py`, `train_pi_robo_async.py` and `eval_droid_policy.py` alike, and must match across the three.

### Execution

The retained `scripts/dynamic_pick/` wrappers are legacy RTC examples. They use
`train_offline_rtc.py` for prefix-conditioned SFT and `RealTimeEXPOFTLearner` for
online training. They are not the current split deployment's launcher/config.
Use [Experiment operations](docs/operations.md) for shared runtime and execution
boundaries; choose RTC-specific settings explicitly when doing an RTC experiment.

## Citation

<!-- TODO(release): fill in the author list and arXiv id below. -->

```bibtex
@misc{dong2026reinforcement,
      title={Reinforcement Learning for Real-Time Vision-Language-Action Policies}, 
      author={Perry Dong and Kuo-Han Hung and Dorsa Sadigh and Chelsea Finn},
      year={2026},
      eprint={2609.18207},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2609.18207}, 
}
```


```bibtex
@misc{dong2026expoft,
      title={EXPO-FT: Sample-Efficient Reinforcement Learning Finetuning for Vision-Language-Action Models},
      author={Perry Dong and Kuo-Han Hung and Tian Gao and Dorsa Sadigh and Chelsea Finn},
      year={2026},
      eprint={2605.25477},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2605.25477},
}
```
