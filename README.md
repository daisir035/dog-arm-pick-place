# 机器狗机械臂抓取、放置与开关灯

机器狗（RDK X5 板）上的 PiPER 机械臂和 D435i 相机，由一台带 GPU 的电脑通过网页控制。输入物体名称后，系统识别、规划并抓取，再放到观测到的桌面上。

开关灯模式支持单个墙面翘板的“按上半部／按下半部”：先用独立的“到开关观察位”任务预览并确认 `OBSERVE`，抬臂转右侧后采集新 RGB-D，再识别、预览并确认 `PRESS`，按一次后撤回。识别预览本身不运动；默认未完成接触标定，按压执行会拒绝。[使用与标定要求](docs/OPERATIONS.md#开关灯按上半部或下半部)。

```mermaid
flowchart LR
  browser[局域网浏览器] -->|8610 / 8611 无登录| console
  subgraph control[控制端：本机 PC]
    console[网页控制台 8610]
    viewer[3D 查看器 8611]
    sam3[SAM3 服务 8603]
    planner[规划服务 8604]
  end
  subgraph server[服务端：机器狗板端]
    workflow[抓取放置流程]
    camera[D435i]
    arm[PiPER / can1]
  end
  console -->|SSH 长连接：下发任务| workflow
  workflow -->|SSH 隧道：单帧 RGB| sam3
  workflow -->|SSH 隧道：单次观测| planner
  workflow --> camera
  workflow --> arm
```

| 目录 | 运行位置 | 内容 |
|---|---|---|
| [`control/`](control) | 控制端（PC） | 网页、3D 查看器、SAM3、抓取和放置规划、机械臂模型 |
| [`server/`](server) | 服务端（板端） | 相机采集、机械臂执行、CAN 维护、手眼标定 |
| [`shared/`](shared) | 两端 | 通信协议、观察位姿、日志和历史清理 |
| [`scripts/`](scripts) | 控制端 | 启动、部署、测试入口 |

分界由 `tests/test_boundaries.py` 保证：服务端不依赖 PyTorch、PyBullet、SciPy，控制端不接触相机和 CAN。网络断开时，机械臂上已下发的动作不受控制端影响，也没有软件急停，**急停只能用现场实体急停**。

## 快速开始

首次部署见 [部署流程](docs/DEPLOYMENT.md)。之后每次只需要：

```bash
scripts/control.sh gui
```

打开 `http://<控制端IP>:8610/`，依次点“启动 SAM3 服务”、“重置 can1”、“使能机械臂”，勾选现场确认后下发流程。

板端或 PC 重启后的恢复步骤见 [重启后如何启动](docs/OPERATIONS.md#重启后如何启动)。

| 文档 | 内容 |
|---|---|
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | 环境要求、部署步骤、升级、回滚 |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | 使用流程、注意事项、安全边界、故障排查 |

## 测试

```bash
scripts/control.sh test
```

测试不连接硬件。需要机械臂 SDK 的用例通过 `DOG_PIPER_TEST_PATH` 指定 SDK 路径。
