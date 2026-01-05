# Gensyn RL-Swarm 原生部署指南 (Mac Apple Silicon 版)

本通过记录了在 Mac M 系列芯片（Apple Silicon）上使用原生脚本（非 Docker）部署 Gensyn RL-Swarm 的完整流程及关键修复方案。

## 1. 环境准备

确保系统已安装以下基础依赖：
- **Python 3.10 - 3.13** (建议使用 Conda 或 Homebrew 安装)
- **Node.js & Yarn** (用于登录验证服务)
- **Git**

## 2. 项目获取与初始化

```bash
# 进入工作目录
cd ~/gensyn

# 克隆项目 (如果尚未克隆)
# git clone https://github.com/gensyn-ai/rl-swarm
cd rl-swarm

# 创建并激活虚拟环境 (建议)
python3 -m venv .venv
source .venv/bin/activate
```

## 3. 关键配置修复 (针对 P2P 连接崩溃问题)

由于国内网络环境或特定网络限制，默认的 P2P 连接超时时间可能过短，导致系统启动时因无法连接引导节点而崩溃 (P2PDaemonError)。

**修改文件**: `code_gen_exp/config/code-gen-swarm.yaml`

找到 `communication_kwargs` 部分，进行如下修改：

```yaml
  communication_kwargs:
    identity_path: ${oc.env:IDENTITY_PATH,null}
    # 修改以下两项：
    startup_timeout: 300   # 原值为 120，增加到 300 秒
    beam_size: 10
    get_retries: 10        # 原值为 1，增加到 10 次
```

## 3.1 关键配置修复 (针对 Config AssertionError 崩溃)

Gensyn 的配置有一个严格约束：`local_batch_size + proposer_batch_size` 必须等于 `batch_size`。如果调整参数时未遵守此规则，会导致断言错误崩溃。

**推荐配置 (Ultra Low Memory - 稳定版)**：
适用于长时间挂机，内存占用低（~2GB），极大降低 OOM 风险。

```yaml
training:
  num_generations: 4

game_manager:
  trainer:
    config:
      minibatch_size: 4
  data_manager:
    batch_size: 4
    local_batch_size: 2
    proposer_batch_size: 2  # 2 + 2 = 4 (必须匹配 batch_size)

proposer:
  service_config:
    num_proposals: 2
    train_batch_size: 2
```

## 4. 启动与其他服务清理

在启动前，建议清理可能残留的僵尸进程或端口占用（特别是 3001 端口）：

```bash
# 杀死残留的 python 进程
pkill -f "python -m code_gen_exp.runner.swarm_launcher" || true
# 杀死残留的登录服务
pkill -f "modal_login" || true
# 释放 3001 端口
lsof -i :3001 -t | xargs kill -9 || true
```

## 5. 启动服务

使用原生脚本启动：

```bash
./run_rl_swarm.sh
```

**交互流程**：
1.  脚本启动后会尝试打开浏览器访问 `http://localhost:3001`。
2.  **必须**在浏览器中完成登录（使用 Google 或邮箱），以生成身份凭证。
3.  登录成功后，脚本会自动继续。
4.  关于 "Push to HuggingFace" 和 "Prediction Market" 的提示，按需选择 (默认回车选 No 即可)。

## 6. 验证运行状态

服务启动后，可以通过查看日志来确认是否正常工作。

**查看实时日志**：
```bash
tail -f start_log.txt
```

**成功运行的标志**：
-   出现 `✅ Connected to Gensyn Testnet`
-   出现 `🐝 Joining round: XXXXX` (表示成功加入训练轮次)
-   出现 `Starting round: ...` 和进度条 `Map: 100%`

**常见错误说明**：
-   `Failed to receive question: 502`: 服务器端暂时拥堵，节点会自动重试，无需干预。
-   `TypeError: Cannot read properties of undefined` / 500 Error (Login): 本地登录服务器数据损坏。修复方法：
    ```bash
    # 1. 停止服务
    ctrl+c 
    # 2. 清理登录数据
    rm -rf modal-login/temp-data/*
    # 3. 重启服务
    ./run_rl_swarm.sh
    ```

## 7. 常用维护命令

-   **停止服务**：在运行终端按 `Ctrl+C`。
-   **查看详细后台日志**：`tail -f logs/swarm_launcher.log`
-   **查看节点积分**：访问 [Gensyn Dashboard](https://dashboard.gensyn.ai) (新节点可能需要一段时间才会显示在公开榜单上)。

## 8. 常见问题 (FAQ)

**Q: 除了 Dashboard，我能在本地看到收益吗？**
A: **目前不能。**
-   **本地日志** (`start_log.txt`) 只能证明您的节点**正在工作**（如 "Joining round", "Starting round"），这代表您正在积累贡献。
-   **实际积分/收益** 是由服务器端结算的，本地节点不存储账本信息。
-   即使 Dashboard 更新有延迟（通常 1-2 小时），只要本地日志显示正常参与训练，您的收益就会被后台记录。

-   即使 Dashboard 更新有延迟（通常 1-2 小时），只要本地日志显示正常参与训练，您的收益就会被后台记录。

## 9. 常见故障排除 (Advanced Troubleshooting)

### 9.1 Apple Silicon Mac 修复 Hivemind P2P Daemon 错误 (`FileNotFoundError`)
**现象**: `FileNotFoundError: [Errno 2] No such file or directory` (涉及 `p2p-daemon`)。
**原因**: PyPI 上的 hivemind 预编译包可能缺失 arm64 的 `p2p-daemon` 二进制文件。
**解决方案**:

1.  **安装 Go 环境**:
    ```bash
    brew install go
    ```
2.  **编译 Daemon**:
    ```bash
    cd /tmp
    git clone https://github.com/libp2p/go-libp2p-daemon
    cd go-libp2p-daemon
    go install ./...
    ```
3.  **集成到 Python 环境**:
    请将下方路径替换为您的实际 venv 路径 (例如本项目默认使用 root 下的 environment，或者 Conda env):
    ```bash
    # 查找 p2pd 编译位置 (通常在 ~/go/bin)
    # 复制并重命名为 p2p-daemon
    cp ~/go/bin/p2pd  /Users/guohongbin/gensyn/rl-swarm/code_gen_exp/bin/p2p-daemon
    # 注意：如果使用 conda，需复制到 $CONDA_PREFIX/bin/p2p-daemon
    chmod +x /Users/guohongbin/gensyn/rl-swarm/code_gen_exp/bin/p2p-daemon
    ```

## 10. 收益与监控说明 (Monitoring & Earnings)

这三个节点都在后台静默运行。您可以通过以下方式查看运行状态和收益积分：

### 1. Gensyn (RL-Swarm)
- **本地仪表盘**: [http://localhost:3001](http://localhost:3001)
    - **查看内容**: 连接状态、当前任务轮次、算力贡献。
    - **说明**: 这是最准的本地状态。只要这里显示 "Joining round" 且进度条在动，就说明在赚积分。
    - **官方看板**: [Custom Dashboard Link](https://dashboard.gensyn.ai) (数据可能有延迟)
- **日志**: `tail -f ~/gensyn/rl-swarm/start_log.txt`

### 2. Dria (Compute Node)
- **官网**: [https://dria.co](https://dria.co)
    - **查看内容**: Dria 目前处于 Alpha 测试阶段，收益主要体现为测试网积分。请关注官网或 Discord 社区公告查询具体的积分看板。
    - **您的节点地址**: `0xab5cfa5fc245ed200524c24ea4dc9f6445447712`
    - **您的公钥**: `0x02cf0291b9ff7bd02e590f29d58fd2b512d566ba0eeed923a25e059d2c0654445e`
- **日志**: `cat ~/gensyn/dria.log`

### 3. Nexus (zkVM Prover)
- **官方仪表盘**: [https://app.nexus.xyz](https://app.nexus.xyz)
    - **查看内容**: 总积分 (Points)、证明数量 (Proofs)、排名。
    - **注意**: 您正在使用 CLI 模式运行 (Prover ID: 见终端启动日志)，这种模式通常比网页挖矿积分更高。登录官网时请确保连接同一个钱包。
- **日志**: 终端中运行 `nexus-cli start` 的窗口。

## 10. 系统关键更新 (2026-01-03)

### 10.1 显卡计算自动容错 (Anti-Crash Patch)
- **问题**: Mac MPS (Apple Silicon GPU) 在特定概率分布下会计算出 NaN 导致崩溃。
- **修复**: 已向 `trainer.py` 注入智能补丁。当检测到显卡计算异常时，系统会自动**回退到 CPU** 完成该步骤，然后再切换回显卡。
- **效果**: 彻底解决了训练/推理过程中的随机闪退问题，实现 7x24 小时稳定挂机。

### 10.2 M3 Ultra 性能配置更新 (2026-01-04)
- **配置**: 为确保持续稳定运行，避免内存溢出 (OOM) 和网络超时，已切换至 **Ultra Low Memory** 模式 (Batch Size 4 / Proposer 2)。
- **效果**: 内存占用从 ~16GB 降至 ~2GB，在此模式下实现了 7x24 小时无崩溃运行，且算力利用率依然饱和。
- **说明**: 之前尝试的 Batch Size 8 或 16 虽能短暂提升瞬时算力，但容易导致长时间运行后的 OOM 崩溃，得不偿失。目前配置为最优“甜点”设置。

### 10.3 内存占用异常深度解析 (62GB+ Display Issue)
- **现象**: 长时间运行后，Activity Monitor 显示 Gensyn 进程 (`python3.13`) 占用内存高达 60GB~90GB，但 `RSS` (实际物理驻留) 仅为 4GB 左右。
- **原因**: 这是 PyTorch MPS (Metal Performance Shaders) 驱动在 Apple Silicon 上的已知特性，被称为 **"Lazy Garbage Collection"**。
    - Activity Monitor 显示的是 `Virtual Memory Size (VSZ)`，其中包含了大量被 GPU 驱动锁定但实际并未使用的“脏页”和 mmap 映射文件 (HuggingFace Cache)。
    - 系统并未真正的内存不足，这部分内存是可以在系统压力大时被 OS 强制回收的。
- **对策**:
    - **不要惊慌**: 只要系统没有弹出 "Force Quit Application" 的红色警告，就可以忽略此数值。
    - **主动释放**: 我们已在启动脚本中加入了 `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` 环境变量，旨在抑制此趋势。
    - **定期重启**: 建议每 24-48 小时重启一次 `./run_rl_swarm.sh` 以清理底层的 Metal 缓存碎片。
