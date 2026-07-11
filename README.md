# MuscleMimic CMU — Full-Body Locomotion Training

基于 [MuscleMimic](https://github.com/amathislab/musclemimic) 的精简版本，专注于 **CMU 人体运动数据的肌肉骨骼运动模仿学习**。

训练一个由 354 条 Hill-type 肌肉驱动的全身人体模型，从 CMU MoCap 数据中学习行走、跑步等运动技能。

## 快速开始

### 环境要求

- **训练**: Linux + NVIDIA GPU (≥12GB 显存推荐)
- **推理/评估**: Linux / macOS
- **Python**: 3.11+

### 一键安装 & 训练

```bash
# 1. 克隆项目
git clone https://github.com/YOUR_USER/musclemimic-cmu.git
cd musclemimic-cmu

# 2. 安装 uv (Python 包管理器)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. 安装依赖 (CUDA 版本)
uv sync --extra cuda --extra smpl --extra gmr

# 4. 登录 Hugging Face (下载预训练模型和 demo 数据)
uv run hf auth login

# 5. 设置 SMPL-H 人体模型 (一次性)
#    从 https://mano.is.tue.mpg.de/ 下载 SMPL+H 和 MANO 模型
#    解压后放到 ~/.musclemimic/smpl/ 下
uv run musclemimic-set-smpl-model-path --path ~/.musclemimic/smpl
cd loco_mujoco/smpl && bash install_smplh.sh && cd ../..

# 6. 准备 CMU 训练数据 (二选一)

# 方式A: 设置已有 AMASS 路径
uv run musclemimic-set-amass-path --path /path/to/your/amass
uv run musclemimic-set-all-caches --path ~/.musclemimic/caches

# 方式B: 下载预计算 GMR cache (无需完整 AMASS)
uv run python scripts/setup_demo_data.py

# 7. 开始训练!
# Demo 训练 (3个动作, ~30分钟)
uv run fullbody/experiment.py --config-name=conf_fullbody_cmu_demo

# 完整 CMU 训练 (21个动作, 覆盖走/跑)
uv run fullbody/experiment.py --config-name=conf_fullbody_cmu
```

### 评估训练结果

```bash
# 查看训练中的 checkpoint
uv run fullbody/eval.py \
  --path outputs/YYYY-MM-DD/HH-MM-SS/checkpoints/XXXXXX/checkpoint_XXX \
  --motion_path CMU/CMU/02/02_01_poses \
  --use_mujoco --stochastic --n_steps 1000 --mujoco_viewer

# 使用预训练模型
uv run fullbody/eval.py \
  --path hf://amathislab/mm-fullbody-base \
  --motion_path CMU/CMU/02/02_01_poses \
  --use_mujoco --mujoco_viewer
```

## 项目结构

```
musclemimic-cmu/
├── fullbody/                  # 训练入口 + 配置
│   ├── experiment.py          # 训练主程序
│   ├── eval.py                # 评估/可视化
│   ├── conf_fullbody_cmu.yaml # CMU 完整训练配置
│   └── conf_fullbody_cmu_demo.yaml  # Demo 快速测试配置
├── musclemimic/               # 核心库
│   ├── algorithms/            # PPO 算法实现
│   ├── environments/          # MyoFullBody 环境
│   ├── runner/                # 训练引擎
│   └── core/                  # 奖励/目标/终止条件
├── loco_mujoco/               # 运动重定向 & 轨迹管理
│   ├── smpl/                  # SMPL-H 重定向 (GMR)
│   ├── trajectory/            # 轨迹数据结构
│   └── task_factories/        # 数据集加载
├── scripts/
│   ├── setup_demo_data.py     # Demo 数据准备
│   ├── retarget_dataset.py    # 批量重定向
│   └── batch_render_cmu.py    # 批量渲染肌肉视频
└── docs/
    └── MIGRATION.md           # 服务器迁移指南
```

## 配置说明

### conf_fullbody_cmu_demo.yaml — Demo 快速测试

- 3 个 CMU 动作
- 2048 并行环境
- 50M 训练步 (~30 分钟 A100)
- 4 层 1024 网络

### conf_fullbody_cmu.yaml — 完整 CMU 训练

- 21 个 CMU 动作 (走/跑)
- 4096 并行环境
- 20 亿训练步
- 8 层 1024 网络

### GPU 显存适配

| GPU | num_envs 推荐 | 配置 |
|-----|-------------|------|
| RTX 4090 24GB | 4096 | 默认 |
| RTX 3090 24GB | 4096 | 默认 |
| A100 40GB | 8192 | 修改 `num_envs: 8192` |
| RTX 3080 12GB | 2048 | 修改 `num_envs: 2048` |
| RTX 2080 8GB | 1024 | 修改 `num_envs: 1024` |

## CMU 数据集

CMU Graphics Lab Motion Capture Database 包含 100+ 被试者的 2000+ 段动作数据，涵盖：

- **行走**: 正常速度、快走、慢走
- **跑步**: 慢跑、冲刺
- **转向**: 转弯、绕圈
- **其他**: 跳跃、踢腿、舞蹈等

数据以 SMPL+H 参数化格式存储 (AMASS 标准)，通过 GMR 重定向到 MyoFullBody 肌肉骨骼模型。

## 引用

如果使用此代码，请引用原论文：

```bibtex
@article{Li2026MuscleMimic,
  title={Towards Embodied AI with MuscleMimic: Unlocking full-body musculoskeletal motor learning at scale},
  author={Li, Chengkun and Wang, Cheryl and Ziliotto, Bianca and Simos, Merkourios and Kovecses, Jozsef and Durandau, Guillaume and Mathis, Alexander},
  journal={arXiv preprint arXiv:2603.25544},
  year={2026}
}
```

## 许可证

Apache 2.0 — 详见 [LICENSE](LICENSE)
