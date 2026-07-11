# 服务器迁移指南

从本地开发机到 GPU 服务器的完整迁移流程。

## 迁移前检查清单

在本地确认以下内容正常工作：

- [ ] `uv sync --extra cuda --extra smpl --extra gmr` 安装成功
- [ ] SMPL-H 模型已生成 (`~/.musclemimic/smpl/SMPLH_NEUTRAL.pkl`)
- [ ] 至少一个 CMU 动作的 retargeting cache 存在
- [ ] `uv run fullbody/experiment.py --config-name=conf_fullbody_cmu_demo` 可以启动

## 方式一：GitHub 克隆（推荐）

### 本地：推送到 GitHub

```bash
cd musclemimic_cmu
git init
git add -A
git commit -m "MuscleMimic CMU: streamlined locomotion training"
git remote add origin https://github.com/YOUR_USER/musclemimic-cmu.git
git branch -M main
git push -u origin main
```

### 服务器：克隆并配置

```bash
# 1. 克隆
git clone https://github.com/YOUR_USER/musclemimic-cmu.git
cd musclemimic-cmu

# 2. 安装环境
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra cuda --extra smpl --extra gmr

# 3. 配置数据路径 (指向服务器上的 AMASS 目录)
uv run musclemimic-set-amass-path --path /data/amass
uv run musclemimic-set-smpl-model-path --path /data/smpl_models
uv run musclemimic-set-all-caches --path /data/musclemimic_caches

# 4. 登录 HuggingFace (如需下载预训练模型)
uv run hf auth login

# 5. 创建 tmux/screen 会话 (防止 SSH 断连)
tmux new -s mm_train

# 6. 开始训练
uv run fullbody/experiment.py --config-name=conf_fullbody_cmu
```

## 方式二：rsync 直接同步

```bash
# 从本地同步到服务器
rsync -avz --progress \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude 'outputs' \
  --exclude '.git' \
  ~/code_musclemimic/musclemimic_cmu/ \
  user@server:/path/to/musclemimic-cmu/
```

## 服务器上需要手动同步的数据

以下数据**不包含在 Git 仓库中**，需要单独传输：

### SMPL-H 模型文件 (必需)

```bash
# 本地压缩
tar -czf smpl_models.tar.gz -C ~/.musclemimic smpl smplh

# 上传到服务器
scp smpl_models.tar.gz user@server:/data/

# 服务器上解压
mkdir -p ~/.musclemimic
cd ~/.musclemimic
tar -xzf /data/smpl_models.tar.gz
```

### AMASS CMU 数据 (训练用)

```bash
# 本地压缩 CMU 子集 (2.1GB)
tar -czf cmu_amass.tar.gz -C ~/.musclemimic/AMASS CMU

# 上传到服务器
scp cmu_amass.tar.gz user@server:/data/amass/

# 服务器上解压
cd /data/amass
tar -xzf cmu_amass.tar.gz
```

### Retargeting Cache (可选，可自动生成)

```bash
# 如果不想在服务器上重新做 retargeting (耗时)
tar -czf cmu_caches.tar.gz -C ~/.musclemimic/caches/AMASS MyoFullBody
scp cmu_caches.tar.gz user@server:/data/musclemimic_caches/AMASS/
```

> **注意**: 如果不同步 cache，首次训练时会自动做 retargeting，每个动作约 2-10 秒。

## 训练命令速查

```bash
# Demo 测试 (3个动作, 30分钟)
uv run fullbody/experiment.py --config-name=conf_fullbody_cmu_demo

# 完整训练 (21个动作, 长时间)
uv run fullbody/experiment.py --config-name=conf_fullbody_cmu

# 后台运行 + 日志
nohup uv run fullbody/experiment.py --config-name=conf_fullbody_cmu > train.log 2>&1 &

# tmux 会话
tmux new -s train
uv run fullbody/experiment.py --config-name=conf_fullbody_cmu
# Ctrl+B D 分离, tmux attach -t train 恢复

# 监控 GPU
watch -n 1 nvidia-smi

# 监控训练日志
tail -f outputs/*/train.log
```

## 常见问题

### CUDA out of memory

减小并行环境数量：
```bash
uv run fullbody/experiment.py --config-name=conf_fullbody_cmu \
  experiment.env_params.num_envs=2048
```

### MuJoCo Warp backend 不可用

检查 warp 安装：
```bash
uv run python -c "import warp; print(warp.__version__)"
# 若失败: uv sync --extra cuda
```

### Weights & Biases 未登录

```bash
uv run wandb login
# 或者禁用: 设置 wandb.mode=disabled
```

### Retargeting 很慢

首次训练需要 retargeting 所有动作，之后会缓存。可以先批量预计算：
```bash
uv run python scripts/retarget_dataset.py \
  --model MyoFullBody --retargeting-method gmr \
  --dataset-file configs/cmu_train_motions.txt \
  --workers 8
```
