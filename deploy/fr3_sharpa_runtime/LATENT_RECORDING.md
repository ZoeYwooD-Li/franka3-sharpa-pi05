# 番茄 π0.5 推理与多模态采集

记录功能默认关闭。通过 SHARPA_ENABLE_LATENT_RECORDING=1 开启，设为 0 或移除变量关闭。开启时使用相同 checkpoint、输入变换、Euler 采样、输出变换和现有 SDK 控制路径。

## 部署输入和模型

- model_loader.py 检查 Orbax manifest、参数布局和归一化资产。policy_config.py 以 JAX/Flax 加载 BF16 权重。绝对、LoRA、Delta 和 Paper 配置沿用部署 UI 的 checkpoint 选择。Episode 保留 checkpoint manifest 和归一化摘要。
- ros_observation.py 根据 ROS 源时间选取三路 RGB 与四组关节反馈。runtime.py 发送三路 RGB、58D 位置和 prompt。Policy.infer 走现有 resize、归一化和 tokenizer。四路配置由既有 ROI 裁剪提供第四路。
- 模型槽 left_wrist_0_rgb / right_wrist_0_rgb 对应部署的 cam2 / cam1。只具备主相机时，当前分支的三路输入契约无法满足。采集器不会补造腕部图像，也不会把主相机复制给其他槽。
- 部署专用主相机 profile 默认关闭 Depth。采集前需要部署机现有相机驱动发布主相机 RGB-D，采集进程只订阅。Depth 和 SHARPA 触觉在该 checkpoint 中没有模型输入槽。模型预处理快照中这两项缺失，原始传感数据单独保存。
- T-Rex 分支的实际 SDK 接口为 read_tactile(route, timeout_s=0.0)，返回设备源时间、帧索引、wrench 和 deformation。若触觉已由驱动发布，优先通过 ROS 订阅。如果只能通过 SDK 读取，在现场核对缓存读取可用性后设置 SHARPA_LATENT_SDK_TACTILE_HZ。独立轮询线程复用已连接的 SDK 手柄。指位列表来自同项目的 T-Rex SDK 集成，可通过 SHARPA_LATENT_TACTILE_ROUTES 覆盖。轮询保持可读原始样本，跳帧根据 frame index 计数。保留全部源帧需要设备提供连续发布接口。

## 运行与标注

先在有完整 checkpoint 的部署机执行离线对照。以下使用现有 Paper RTC 示例，其他模式沿用其 checkpoint 参数。

```bash
SHARPA_DEPLOY_IMAGE_INPUT=three SHARPA_DEPLOY_TASK_MODE=tomato-b \
  bash deploy/fr3_sharpa_runtime/serve.sh --model full-delta --enable-paper-rtc \
  --smoke-only --latent-benchmark 10 --report /path/to/latent-ab.json
```

对照使用固定 Observation 和 RNG，保留 Paper 的相关噪声采样，报告绝对动作最大误差、预热后延时、设备 allocator 指标和进程 RSS。此命令只做离线模型推理。设置 SHARPA_LATENT_MODE=final_step 可重复测量；需同时启用记录并设置数据根目录和 Episode ID。现有 200 ms Observation 新鲜度门和 RTC 截止时间照常生效。

在 ROS/Pixi 环境运行只读发现命令。

```bash
python -m deploy.fr3_sharpa_runtime.latent_ros --discover
```

采集器会从已发布的 ROS 图发现 cam0 命名空间下的 Depth 和 CameraInfo。--streams 接受 JSON 对象，以实际 topic 为键，值至少指定 kind（例如 depth、camera_info、extrinsics、tactile、robot_state）和 type（ROS 完整类型名）。可额外指定 unit、sensor_id、finger、calibration。驱动采用 latched 发布时可设置 transient_local 为 true。已配置但未发布的 topic 写入 sensors-status.json。显式填写 Depth 单位，编码本身不保证设备单位。

同一 Episode 的 UI 和 ROS 采集终端都应导出相同的环境变量。UI 会把环境传给 policy 和 SDK 子进程。以下是成功与失败两条采集会话模板，按真实结果在各进程退出后标注。

```bash
# 成功样本的会话环境
export SHARPA_ENABLE_LATENT_RECORDING=1 SHARPA_LATENT_EPISODE=tomato-001
export SHARPA_LATENT_ROOT=/path/to/tomato_latent_dataset SHARPA_LATENT_MODE=all_steps
# 在 ROS/Pixi 终端
python -m deploy.fr3_sharpa_runtime.latent_ros --streams /path/to/real-ros-streams.json
# 在继承相同环境的另一终端，用原有 UI 核对并执行
bash deploy/fr3_sharpa_control/ui.sh
# 各进程退出后按真实结果标注
python -m deploy.fr3_sharpa_runtime.latent_dataset label "$SHARPA_LATENT_ROOT" tomato-001 success
```

```bash
# 失败样本的会话环境
export SHARPA_ENABLE_LATENT_RECORDING=1 SHARPA_LATENT_EPISODE=tomato-002
export SHARPA_LATENT_ROOT=/path/to/tomato_latent_dataset SHARPA_LATENT_MODE=all_steps
# 在 ROS/Pixi 终端
python -m deploy.fr3_sharpa_runtime.latent_ros --streams /path/to/real-ros-streams.json
# 在继承相同环境的另一终端
bash deploy/fr3_sharpa_control/ui.sh
# 各进程退出后按真实结果标注
python -m deploy.fr3_sharpa_runtime.latent_dataset label "$SHARPA_LATENT_ROOT" tomato-002 failure
```

中断标签为 interrupted。每轮使用新的 Episode ID。各进程异步提交事件，成功提交的 SQLite 事务在进程中断后仍可读取。状态文件记录队列丢弃、写入失败、落盘字节和起始可用空间。到达 ROS 回调之前的丢包可能无法计数。

## 保存字段和读取

```text
tomato_latent_dataset/
  dataset_manifest.json
  episodes/<id>/
    metadata.json
    policy.sqlite3
    runtime.sqlite3
    motion.sqlite3
    sensors.sqlite3
    sdk-tactile.sqlite3
    <producer>-status.json
```

| 数据 | 内容 |
| --- | --- |
| policy / inference | inference_id 同时关联 Observation 和 Action Chunk。原始策略请求、实际模型输入张量、prompt token IDs 和 masks、归一化动作、策略输出动作、JAX RNG key 和 RTC sampler 参数 |
| activations/vision/<view> | SigLIP So400m/14 的 27 层输出 [layer, batch, patches, width]。224×224 输入对应 16×16 patch grid |
| activations/vlm | Gemma 2B 的 18 个 block，输出 [layer, batch, prefix_tokens, 2048]。按图像槽顺序标记视觉 token，尾部是 tokenized prompt，可能含离散 proprio。mask 和位置字段标记 padding |
| activations/action_expert | Gemma 300M 的 18 个 block，输出 [denoising_step, layer, batch, action_tokens, 1024]。保留 50 个动作 token、实际 flow time 和 0-based step ID。软 RTC 记录 VJP 前向辅助输出，训练 RTC 沿用硬前缀计算 |
| runtime / adapted_chunk | 动作 adapter 后的分组指令与传输阶段时间 |
| motion / postprocessed_chunk, command_sent | SDK 裁剪或限位投影后的 chunk，以及 SDK hand send 和 arm ROS publish 成功后的发送值。包含 ROS 时间、序号、可选 RTC 相位和过渡候选 ID |
| runtime / next_observation | 串行现有执行 trace 的下一次实测快照。RTC 查询下一次策略请求和连续 ROS 反馈，重叠时序保留 |
| sensors / sensor | 主相机 RGB-D、校准和显式配置的 ROS 流。保存 CDR、ROS 字段、编码、步幅、源时间和接收时间。关节状态提供 position、velocity、effort（以设备发布为准） |
| sdk-tactile / sensor | 可选。SDK 原始 wrench、变形图、设备标识和源时间。不要求固定通道或图像尺寸 |

Layer ID 为 0-based 数组索引，各块输出取 final norm 之前的残差。各数组保留 shape、原 dtype 和存储 dtype。默认 BF16 按原位模式存于 uint16，读端恢复 BF16，缺少 ml_dtypes 时恢复为 FP32 数值。SHARPA_LATENT_DTYPE=float16 只转换落盘的 activation。final_step 只缩减 Action Expert 的去噪步数，仍保存所有层与 token。

时间对齐使用同一部署机的 monotonic 时间，同时保留 Unix、ROS 和 SDK 源时间。主相机 RGB 按策略实际选定的 ROS 源 stamp 查找。Depth 按不晚于 Observation 的最近接收时间查找（默认 200 ms），保留设备时间供复核。触觉按相邻 Observation 的接收时间窗读取全部已保存样本，未插值。位姿、夹爪状态和外参只有源系统发布且配置采集时才有记录。

```python
from deploy.fr3_sharpa_runtime.latent_dataset import Episode, image_pixels

episode = Episode("/path/to/tomato_latent_dataset/episodes/tomato-001")
query = next(episode.events("policy", "inference"))["inference_id"]
layer = episode.layer(query, 7, branch="action_expert", step=0)
aligned = episode.aligned(query)
rgb_samples = aligned["sensors"].get("/cam0/color/image_raw", [])
rgb = image_pixels(rgb_samples[0]) if rgb_samples else None
depth_samples = aligned["sensors"].get("/actual/depth/topic", [])
depth = image_pixels(depth_samples[0]) if depth_samples else None
tactile = aligned["sensors"].get("sdk-tactile", [])
predicted = aligned["inference"]["data"]["predicted_action_chunk"]
commands = [event["data"]["executed_action"] for event in aligned["executed_action"]]
```

## 容量

BF16、三路、256 个 prompt 槽、10 次去噪的 activation 约 135.14 MiB/推理，其中 vision 45.56、VLM 72、expert 17.58 MiB。四路约 168.33 MiB/推理。三路 final_step 约 119.32 MiB/推理。按每秒两次推理，三路 all_steps 约 15.84 GiB/分钟、79.18 GiB/5 分钟。四路约 19.73 GiB/分钟、98.63 GiB/5 分钟。以上另计图像、触觉、SQLite 开销。

离线写入三条真实尺寸的三路张量，平均序列化和 SQLite 提交约 191 ms/条，进程峰值 RSS 增量约 440 MiB，无丢弃。两条 policy 队列加正在写出的一条，最多持有约 405 MiB 的三路 activation 纯张量，另计 GPU 正在计算的输出和临时量。真实 GPU 推理耗时和显存增量通过完整 checkpoint 的离线对照测量。

```bash
python -m deploy.fr3_sharpa_runtime.latent_benchmark /path/to/available-scratch --views 3 --events 3
```

## 闭环仿真验证与实机基准

使用完整 Paper T3 的 step 7999，训练式 Paper RTC 在闭环仿真中采集 83 次推理，零丢弃。各记录的关节输入与对应仿真帧一致，每条 Action Expert 张量为 [10, 18, 1, 50, 1024] BF16。该仿真运行到 22 s 的未托举早停。完整序列可由离线读取器载入，用于 UMAP。

该训练式 checkpoint 的工控机离线基准使用 SHARPA_DEPLOY_MODEL_TYPE=train-paper-rtc、SHARPA_TRAIN_RTC_MAX_DELAY=10 和 --enable-train-paper-rtc。模型侧延迟和显存在实际运行策略的 GPU 主机测量，工控客户端记录端到端延迟。现有 --latent-benchmark 测模型侧开销，实际启用记录的离线回放用于测量设备到主机传输和写盘的影响。仿真未实测真实传感器和机器人控制时序。
