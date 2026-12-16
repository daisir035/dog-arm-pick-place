# 部署流程

两台机器：**控制端**是带 GPU 的 PC，**服务端**是机器狗上的 RDK X5。代码都放在控制端的这个仓库里，`scripts/control.sh deploy` 只把 `server/` 和 `shared/` 同步到板端。

## 1. 环境要求

| | 控制端（PC） | 服务端（板端） |
|---|---|---|
| 系统 | Linux x86_64，NVIDIA GPU | RDK X5，aarch64，Ubuntu |
| Python | 3.10 | 3.10 |
| 工具 | `uv`、`rsync`、`ssh` | `flock`、`rsync`，免密 `sudo`（重置 CAN 用） |
| 依赖 | 下文两个环境 | NumPy、Pillow、python-can、pyrealsense2、pyAgxArm |
| 硬件 | | D435i 接 USB 3，USB-CAN 接机械臂 |

板端 `sudo -n` 必须可用，否则“重置 CAN”会失败，其余功能不受影响。

## 2. 控制端

### 2.1 SSH 免密

```bash
ssh smalldog true
```

这条命令必须不输入密码就能成功。主机名写在 `~/.ssh/config` 里，控制台使用批处理模式，不会提示输入密码。

### 2.2 规划环境

这个环境运行网页、3D 查看器和规划。本机没有 `python3-venv`，所以用 `uv`：

```bash
uv venv --python 3.10 control/.venv
```

```bash
uv pip install --python control/.venv/bin/python -r control/requirements.txt
```

### 2.3 SAM3 环境

SAM3 需要 GPU，单独一个环境，源码和权重（约 3.4 GB）不进本仓库。环境要能 `import torch` 和 SAM3 依赖，并装有 NumPy、Pillow。在 `deploy.env` 里写明解释器、源码目录和权重路径。

### 2.4 配置

```bash
cp deploy.env.example deploy.env
```

| 变量 | 含义 |
|---|---|
| `SERVER_HOST` | 板端 SSH 主机名；机械臂和相机直接接在本机时填 `local`，不走 SSH，此时在 `server/server.env` 写本机的 `DOG_PIPER_SERVER_PYTHON` 和 `DOG_PIPER_CAN`。移动速度用 `DOG_PIPER_SPEED`（百分比，默认 50；开关按压固定 5%）|
| `SERVER_ROOT` | 板端部署目录 |
| `SERVER_PYTHON` | 板端 Python，需已装好相机和机械臂 SDK |
| `ARM_CAN` | 机械臂 CAN 接口，smalldog 上是 `can1`。**不要写 `can0`**，那是板载 SPI CAN |
| `PLANNER_PYTHON` | 2.2 的解释器 |
| `GPU_PYTHON`、`SAM3_SOURCE`、`SAM3_CHECKPOINT` | 2.3 的解释器、源码、权重 |
| `CONSOLE_BIND` | `0.0.0.0` 开放局域网，`127.0.0.1` 只允许本机 |
| `CONSOLE_PORT`、`VIEWER_PORT` | 网页和 3D 查看器端口，默认 8610、8611 |

## 3. 服务端

### 3.1 准备 Python 环境

smalldog 可以直接用现有的 `/home/sunrise/OpenClawPi/.venv`。新板子需要自建环境，装入 `server/requirements.txt` 中的依赖和 pyAgxArm。板端 pyrealsense2、pyAgxArm 使用本地 wheel 或源码安装。

### 3.2 确认接口

```bash
ssh smalldog 'for c in can0 can1; do echo $c $(readlink /sys/class/net/$c/device/driver); done'
```

机械臂接口是驱动为 `gs_usb` 的那个。USB-CAN 插拔后编号可能变化，**以驱动为准，不要只看编号**。

### 3.3 部署

```bash
scripts/control.sh deploy
```

部署只覆盖 `server/` 和 `shared/`，不动板端 `runs/`。标定 `server/hand_eye.json` 随代码同步，所以**重新标定后要改仓库里的文件再部署**。

### 3.4 验证

```bash
scripts/control.sh status
```

返回 JSON 中应有相机，`can.up` 为 `true`。接口未启动时属于正常现象，在网页上点“重置 can1”即可。

## 4. 开放局域网

把 `CONSOLE_BIND` 设为 `0.0.0.0` 后启动：

```bash
scripts/control.sh gui
```

启动时打印所有局域网地址。页面没有登录，局域网内任何人都能直接打开并操作。

如果其他机器打不开页面，检查 PC 防火墙是否放行 8610 和 8611。使用 ufw 时：

```bash
sudo ufw allow from 192.168.66.0/24 to any port 8610:8611 proto tcp
```

把网段换成实际局域网。**不要把这两个端口转发到公网。**详见[注意事项](OPERATIONS.md#网络安全)。

## 5. 升级与回滚

升级：

```bash
git pull
```

```bash
scripts/control.sh deploy
```

然后重启控制台。改动规划代码后，服务由控制台启动但独立于控制台运行，还需要停掉旧的规划服务再点按钮：

```bash
pkill -f control/arm_only_plan_server.py
```

SAM3 代码有改动时同理，对应 `control/arm_only_sam3_service.py`。

回滚：`git checkout <版本>` 后重新执行 `deploy` 并重启控制台。

## 6. 从旧目录迁移

旧代码在 `OpenClawPi/demos/dog_piper`，本仓库与它互不依赖。有两点差异：

- 不再需要单独的 `serve` 和 `tunnel` 终端，隧道由控制台的 SSH 长连接提供。不要同时运行旧 `tunnel`，它会占用板端 8603、8604。
- 板端目录换了，`latest_grab.json` 不继承。切换后要**先做一次抓取**才能放置，空爪演练同样需要上次抓取的物体尺寸。
