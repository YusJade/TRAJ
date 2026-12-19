# RePO-VLA 两阶段 Pi0 训练指南（Stage I: RAI $\to$ Stage II: VCR）

本文档说明如何使用 `TRAJ` 采集并完成 **PAS-VF 价值标注**后的单臂轨迹数据集，基于 `OpenPi`（`Physical-Intelligence/openpi`）完成 **RePO-VLA** 论文的两阶段微调训练、在线推理服务部署与 `[5000, 6000]` 闭环评估。

---

## 1. 两阶段训练整体架构

```mermaid
flowchart LR
    D["PAS-VF 标注后的 TRAJ HDF5 数据集\n(clean / perturbed / rollout_recovery / fail)"]
    S1["Stage I: RAI (恢复感知初始化)\n洁净成功 + TSER 恢复后缀重置 (t=0)\n按权重 λ 混合微调 pi0_base"]
    S2["Stage II: VCR (价值条件精调)\n继承 Stage I 权重\n全量未切分轨迹 + Prefix Value Token e_val(v_t)"]
    DEP["在线部署与 [5000, 6000] 评估\n固定高价值锚点 v = 1.0\n无在线故障检测器自主恢复"]

    D -->|"剔除失败前缀与纯失败"| S1
    S1 -->|"Checkpoint 参数继承"| S2
    D -->|"读取逐帧 value_label ∈ [0,1]"| S2
    S2 -->|"pi0-serve (ws://:8000)"| DEP
```

### 为什么分两阶段？
1. **Stage I — Recovery-Aware Initialization (RAI，论文 Sec. 3.1 Eq. 1)**：
   - 原始恢复轨迹（`expert_perturbed` 与 `rollout_failure_recovery`）同时包含导致偏离的**错误前缀**与随后的**规划器恢复后缀**。若整条直接做行为克隆，策略会把“先犯错”学成“触发纠正的前提”（因果混淆）。
   - RAI 通过 **TSER（Trajectory Slicing with Episode Reset）** 在内存中直接截取 `[recovery_start_frame : T]` 作为独立 episode（时间从 $t=0$ 重新开始、不跨边界拼接历史），与洁净成功轨迹按权重 $\lambda$（`rai_lambda`）联合微调 `pi0_base`，让模型学会**仅凭当前异常状态直接生成恢复动作**。
2. **Stage II — Value-Conditioned Refinement (VCR，论文 Sec. 3.3 Eq. 5)**：
   - 从 Stage I checkpoint 继承权重，回到**全量未切分的原始轨迹** $\mathcal{D}_{total}$，将 PAS-VF 回写的逐帧价值标签 $\hat{v}_t \in [0, 1]$ 经正余弦编码 + 两层 $\text{MLP}_{val}$ 投射为独立的 **Value Token $\mathbf{e}_{val}$** 注入 `Pi0` 的 Prefix 双向注意力流。
   - 模型在同一条轨迹内利用 $\hat{v}_t = 0.0$（错误前缀）、$\hat{v}_t = V(\tau_{fail})(1 - t/T)^3$（纯失败早期运动先验保留 + 末段快速衰减）和 $\hat{v}_t = 1.0$（成功与恢复动作）区分好坏动作模式；**部署推理时恒定输入高价值锚点 $v = 1.0$**，无需在线运行 PAS-VF 或故障检测器即可自主回到成功流形。

---

## 2. 两阶段数据取用与标签规则对照

`TrajPi0Dataset`（`traj/pi0_training/dataset.py`）直接从 HDF5 目录按阶段在线构造样本（无需重复导出多份 GB 级 Parquet 副本，且严格强制 `split == "train"` 且 `seed ∈ [3000, 4000]`）：

| 轨迹类别 (`category`) | Stage I: RAI 取用规则 | Stage II: VCR 取用规则 | Stage II 逐帧 `value_label` ($\hat{v}_t$) |
| --- | --- | --- | --- |
| `expert_clean` | 全段保留 `[0 : T]`（常规组，权重 `1.0`） | 全段保留 `[0 : T]` | 全帧 `1.0` |
| `rollout_success` | 全段保留 `[0 : T]`（常规组，权重 `1.0`） | 全段保留 `[0 : T]` | 全帧 `1.0` |
| `expert_perturbed` | **TSER 截取** `[t_rec : T]`（恢复组，权重 `λ`，丢弃注入错误段） | 全段原始轨迹 `[0 : T]` | `[0 : t_onset)` 为 `1.0`，`[t_onset : t_rec)` 为 `0.0`，`[t_rec : T]` 为 `1.0` |
| `rollout_failure_recovery` | **TSER 截取** `[t_rec : T]`（恢复组，权重 `λ`，丢弃策略失败前缀） | 全段原始轨迹 `[0 : T]` | `[0 : t_rec)` 为 `0.0`，`[t_rec : T]` 为 `1.0` |
| `rollout_fail` | **完全剔除** | 全段原始轨迹 `[0 : T]` | 可靠性衰减 $V(\tau_{fail}) \cdot (1 - t/T)^3$ |

> **Episode 边界动作块保护**：无论全段还是 TSER 切片，任意采样时刻 $t$ 的未来动作块 `[action_horizon, 8]`（默认 `50` 步）严格限制在当前切片终点内；不足 `action_horizon` 的尾部用当前 episode 最后一帧动作保持填充，绝不跨 episode 越界。

---

## 3. 对 OpenPi 训练代码的改造说明

本仓库同时提供**零侵入运行时挂载桥接**（`traj/pi0_training/openpi_bridge.py`，推荐，无需手工改 `openpi` 源码即可通过 `traj pi0-train` 直接运行）和**等价的 Git 源码补丁**（`patches/openpi_repo_vla.patch`）。核心调整共 5 项：

1. **单臂 8D 训练动作 32 维补零修复（`TrajDroidValueInputs` / `droid_policy.py`）**
   - `pi0_base` 内部投影层固定 `action_dim = 32`。原版 `DroidInputs` 只对 8D `state` 做了 32 维零填充，漏掉了训练期 `actions` 的 32 维零填充；现已补齐 `pad_to_dim(actions, 32)`，并在推理输出经 `TrajDroidOutputs` 切回前 8 维（`[7 关节角, 1 夹爪]`），第三路空相机 `right_wrist_0_rgb` 置零且 `image_mask = False`。
2. **单臂 `(7, -1)` 相对关节动作变换（`DeltaJointActions` / `AbsoluteJointActions`）**
   - 默认开启 `use_delta_joint_actions: true`：前 7 个机械臂关节训练相对当前关节角的差值 $\Delta q = a_{t+k} - q_t$，第 8 维归一化夹爪指令 `[-1, 1]` 保持绝对值；推理输出自动加回当前 $q_t$ 还原为 ManiSkill `pd_joint_pos` 绝对关节目标。
   - `norm_stats.json` 在执行 `(7, -1)` Delta 变换**之后**统计 32 维 `state` 与 `actions` 的均值/标准差/分位数，避免归一化失配；而 `value` 保持原生 $[0, 1]$ **不做 Z-Score 归一化**。
3. **`Observation.value` 字段扩展（`openpi/models/model.py`）**
   - 在 `Observation` 结构、`from_dict`、`to_dict` 与 `preprocess_observation` 中透传 `value: float32 [*b, 1]`（训练读数据集 `value_label`，推理读客户端 `value_token`，缺省回退为 `1.0`）。
4. **`ValueConditionedPi0` Prefix 价值 Token 注入（`openpi/models/pi0.py`）**
   - 新增两层 `value_mlp_in` / `value_mlp_out`（宽度对齐 `PaliGemma` 的 `2048` 维）：
     $$\mathbf{e}_{val} = \text{Linear}_{out}\big(\text{swish}(\text{Linear}_{in}(\text{posemb\_sincos}(v_t)))\big)$$
   - 在 `embed_prefix` 末尾拼入 `[B, 1, 2048]` 的 $\mathbf{e}_{val}$，设 `input_mask = True`、`ar_mask = False`：使图像、语言指令与 Value Token 在 Prefix 层双向互注意力，且在 `sample_actions` 的 10 步流匹配去噪循环中自动驻留 `kv_cache`（零额外去噪步开销）。
5. **权重加载器 `missing_regex` 放行（`openpi/training/weight_loaders.py`）**
   - 将 `CheckpointWeightLoader` 的 `missing_regex` 从 `".*lora.*"` 扩展为 `".*lora.*|.*value_.*"`，确保 Stage I 加载 `pi0_base` 或 Stage II 加载 Stage I checkpoint 时，新增的 `value_mlp_*` 参数不会触发 `PyTree equality` 校验崩溃，且在 LoRA / Full 模式下均保持可训练。

---

## 4. 快速开始（GPU 服务器操作流程）

### 4.1 前置条件
1. 已安装 `TRAJ` 与 `openpi` 环境（参考仓库根目录部署流程，`/root/rl/TRAJ` 与 `/root/rl/openpi` 并排存放，`pi0_base` 权重位于 `/root/rl/openpi_assets/pi0_base/params`）。
2. 数据集已完成 PAS-VF 推理回写（即运行过 `traj infer-value`，HDF5 中已含 `error_recovery/value_label` 与 `pas_vf_labeled = True`）。
3. （可选）如果你希望直接把补丁打进 `openpi` 源码树：
   ```bash
   cd /root/rl/openpi
   git apply /root/rl/TRAJ/patches/openpi_repo_vla.patch
   ```
   > 若使用下方的 `traj.cli pi0-train` / `run_pi0_two_stage.sh`，运行时桥接层会自动在内存中完成挂载，不打补丁也可直接训练。

### 4.2 一键执行两阶段训练

在算力机上直接运行封装脚本 [scripts/run_pi0_two_stage.sh](file:///home/peiyu/codefield/RL/TRAJ/scripts/run_pi0_two_stage.sh)：

```bash
cd /root/rl/TRAJ

# 默认 LoRA 模式（适配单张 24GB~48GB GPU，如 RTX 3090 / 4090 / L40）
OPENPI_ROOT=/root/rl/openpi \
DATA_DIR=/root/rl/TRAJ/data \
BASE_PARAMS=/root/rl/openpi_assets/pi0_base/params \
FINETUNE_MODE=lora \
BATCH_SIZE=8 \
STAGE1_STEPS=15000 \
STAGE2_STEPS=15000 \
bash scripts/run_pi0_two_stage.sh
```

若在多卡 80GB A100/H100 上进行全参数 FSDP 微调，只需切为 `FINETUNE_MODE=full`（并在 [configs/pi0_two_stage.yaml](file:///home/peiyu/codefield/RL/TRAJ/configs/pi0_two_stage.yaml) 中将 `fsdp_devices` 设为 GPU 数量，如 `2` 或 `4`）。

### 4.3 分步手动运行（便于单独调参或断点续训）

以下所有命令统一使用 `openpi/.venv/bin/python` 并挂载 `PYTHONPATH`：

```bash
export OPENPI_ROOT=/root/rl/openpi
export TRAJ_ROOT=/root/rl/TRAJ
export PYTHONPATH="${TRAJ_ROOT}:${OPENPI_ROOT}/src:${OPENPI_ROOT}/packages/openpi-client/src:${PYTHONPATH:-}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
PY="${OPENPI_ROOT}/.venv/bin/python"
```

#### Step 1：检查两阶段样本切分与标签统计
```bash
$PY -m traj.cli pi0-inspect --data-dirs ./data --rai-lambda 1.0
```
该命令会打印 Stage I（常规帧数 vs TSER 恢复切片帧数、剔除的纯失败数）与 Stage II（全量样本数、`value_label` 分布统计）。

#### Step 2：生成 32D `(7, -1)` Delta `norm_stats.json`
```bash
$PY -m traj.cli pi0-stats --data-dirs ./data --mode lora
```
毫秒级完成全部样本与未来动作块的统计，自动写入 `assets/pi0_traj/pi0_traj_{rai,vcr}_lora/traj_pi0_single_arm/norm_stats.json`。

#### Step 3：运行 Stage I — RAI（恢复感知初始化）
```bash
$PY -m traj.cli pi0-train \
  --stage rai \
  --mode lora \
  --data-dirs ./data \
  --openpi-root "${OPENPI_ROOT}" \
  --init-params /root/rl/openpi_assets/pi0_base/params \
  --rai-lambda 1.0 \
  --batch-size 8 \
  --steps 15000 \
  --overwrite
```
- 断点续训：去掉 `--overwrite`，改为 `--resume`。
- 产出权重路径：`checkpoints/pi0_two_stage/pi0_traj_rai_lora/stage1_rai/15000/params`。

#### Step 4：运行 Stage II — VCR（价值条件精调）
```bash
$PY -m traj.cli pi0-train \
  --stage vcr \
  --mode lora \
  --data-dirs ./data \
  --openpi-root "${OPENPI_ROOT}" \
  --batch-size 8 \
  --steps 15000 \
  --overwrite
```
- 默认 `init_from_stage1: true` 会自动检索并继承 Stage I 最新步数的 `params`，同时初始化 `value_mlp_in` / `value_mlp_out`。
- 产出权重路径：`checkpoints/pi0_two_stage/pi0_traj_vcr_lora/stage2_vcr/15000/params`。

---

## 5. 部署推理服务与 `[5000, 6000]` 闭环评估

### 5.1 启动 Stage II VCR WebSocket 推理服务（固定 $v = 1.0$ 锚点）
```bash
$PY -m traj.cli pi0-serve \
  --checkpoint-dir ./checkpoints/pi0_two_stage/pi0_traj_vcr_lora/stage2_vcr/15000 \
  --stage vcr \
  --mode lora \
  --port 8000 \
  --value-token 1.0 \
  --openpi-root "${OPENPI_ROOT}"
```
> 如需做消融对比（例如对比 Stage I RAI checkpoint 或测试论文 Fig. 6b 中低价值锚点 `--value-token 0.0` 的退化现象），只需切换 `--stage rai` 或修改 `--value-token 0.0`。

### 5.2 在 ManiSkill 环境中运行标准与对抗扰动评估（`eval` 种子 `[5000, 6000]`）
在另一个终端使用 ManiSkill Python 环境连接 `8000` 端口：

```bash
# 1) 标准无扰动闭环评估
python -m traj.cli eval \
  --task StackCube-v1 \
  --split eval \
  --episodes 50 \
  --seed-start 5000 \
  --policy-backend websocket \
  --ws-host 127.0.0.1 \
  --ws-port 8000 \
  --value-token 1.0

# 2) 在线强制滑落扰动评估（测策略无外部规划器接管时的自主恢复成功率）
python -m traj.cli eval \
  --task StackCube-v1 \
  --split eval \
  --inject-perturbation \
  --perturbation-mode open_gripper \
  --episodes 50 \
  --seed-start 5000 \
  --policy-backend websocket \
  --ws-host 127.0.0.1 \
  --ws-port 8000 \
  --value-token 1.0
```

---

## 6. 显存调优与常见问题速查

| 现象 / 报错 | 原因分析 | 解决方法 |
| --- | --- | --- |
| 24GB 显卡（如 RTX 3090）训练 OOM | `batch_size=32` 或 JAX 预分配显存过高 | 将 `--batch-size` 降至 `4` 或 `8`，保持 `--mode lora`，并设置 `export XLA_PYTHON_CLIENT_MEM_FRACTION=0.88` 或 `XLA_PYTHON_CLIENT_ALLOCATOR=platform` |
| `Stage II VCR requires PAS-VF labeled trajectories` | 存在 `rollout_fail` 轨迹尚未执行 `traj infer-value` 回写 | 先执行 `traj infer-value --checkpoint-dir checkpoints/pas_vf_vjepa2 --input-dirs ./data` |
| `SeedOutOfRangeError` / `Refusing non-train episode` | 数据目录中混入了 `[5000, 6000]` 的评估集文件 | 只传入 `train` 数据目录（如 `data/expert` 与 `data/rollout/.../train`），严格隔离评估集 |
| `Norm stats not found` | 直接调用了底层 `openpi` 脚本而未先跑 `pi0-stats` | 运行 `$PY -m traj.cli pi0-stats --data-dirs ./data --mode lora`（若走 `traj pi0-train` 会自动检测并生成） |
| 首次推理客户端超时断开 | JAX 首次 `sample_actions` JIT 编译需 30~90 秒 | `configs/pi0_single_arm.yaml` 已将 `websocket.timeout_s` 设为 `600.0`，等待首轮编译完成即可 |
