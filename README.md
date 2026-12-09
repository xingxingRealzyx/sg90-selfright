# 双 SG90 三节杆自起立

三段刚体以两只 SG90 位置舵机相连。直立时下关节绕局部 Y 轴转动，上关节绕局部 X 轴转动。足板放在水平面上，MuJoCo 的自由关节允许整机平移和绕三个轴转动。它通过杆段触地、舵机折叠与重心转移起身。结构参考了 HomeMadeGarbage 的两轴自起立机器人 poco，本项目的机械件、SG90 参数、训练策略和验收场景独立建立。[原作模型与实机资料](https://github.com/homemadegarbage/SelfRisingRobot)

## 当前瓷白样机的训练与演示

[四向推倒演示 MP4](results/integrated/showcase.mp4) · [正式验证与逐次结果](results/integrated/README.md) · [冻结策略](runs/integrated/policy.npz)。一体式 CAD 已完成 mjlab GPU 训练，并将相同权重迁移到独立 PyBullet。正式 64 次试验中达到完整标准 63 次，其中 32 次静置倒地全部起身、32 次从站立受推有 31 次达标。

## 外观设计

当前瓷白样机采用三个承力壳与两只内置 SG90。[SolidCraft 一体式总装](industrial-design/integrated/robot.sc) · [装配和打印](industrial-design/integrated/README.md) · [同源 MuJoCo 模型](simulation/integrated/train.xml) · [Bullet 模型](simulation/integrated/robot.urdf)。本文后半部分的早期策略数据来自第一版骨架。

## 使用与复现

- 在 SolidCraft 打开 [可编辑装配](cad/assembly.sc)。[装配 STEP](cad/assembly.step) 可供其他 CAD 使用。各打印件图纸和文件在 [cad](cad/)。
- [robot.xml](robot.xml) 同时用于 GPU 训练和独立原生 MuJoCo 评估。每个物理步长为 2 ms，每 10 步更新一次位置指令。
- [train.py](train.py) 在 mjlab 的 Simulation 上通过 MuJoCo-Warp 进行批量物理仿真，使用 PyTorch 实现 PPO。成功的四向起立示范用于初始化策略，随后更新策略和价值网络。[teachers.py](teachers.py) 提供训练阶段的示范动作。
- [evaluate.py](evaluate.py) 用 NumPy 执行导出的策略，在原生 MuJoCo 中分别从前、后、左、右落地姿态起立，并在站稳后向四个方向施力。逐个种子记录姿态、是否真正倒地及是否站稳，并与双舵机中位指令对照。

本地查看策略表现需要 Python 3.11 或 3.12。录制视频还需要系统能找到 FFmpeg。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install "mujoco==3.11.0" numpy pillow
python evaluate.py --policy runs/orthogonal/robust/actor_0010.npz --trials 4 --video /tmp/sg90-demo.mp4 --json /tmp/sg90-demo.json
```

### 舵机与推理

SG90 按模拟位置舵机建模。4.8 V 时取单只质量 9 g、堵转力矩 0.1765 N·m、空载速度约 8.73 rad/s。仿真指令相对机械中位限制在 ±80°，每 20 ms 限制目标角变化。力矩上限与实际带载速度、齿隙、外壳和舵盘尺寸应在所用批次实测。[TowerPro 规格](https://towerpro.com.tw/product/sg90-analog/)

策略接收足板坐标系内的世界竖直方向、足板三轴角速度，以及此前两个周期实际下发的两个目标角，共 10 个输入。推理输出上、下两个舵机的角度指令，数组顺序为 hip、knee。足板直立、中位时竖直向量应为 (0, 0, 1)。IMU 的重力方向来自姿态融合，单位角速度为 rad/s。标准三线 SG90 没有对外关节角反馈。

```sh
mkdir -p results
python export_c.py --policy runs/orthogonal/robust/actor_0010.npz --output results/policy.h --verify
```

C99 推理头文件依赖 libm，应用层负责按 50 Hz 调用。初始化时把最后发送的两个关节角传给 sg90_init；调用 sg90_step 后，将相对中位的弧度目标按实测零位、转向、行程转换为对应的 PWM。机械件和推理接口供打样使用，实物质量、供电、摩擦和传感器延迟会影响能否复现仿真结果。

## 第一版骨架验证记录

当前可复现的是在本机完成的三维示教和原生 MuJoCo PPO 训练。其 [逐次评估](runs/orthogonal/robust/validation.json) 包含四向平躺和四向外推的配对种子。云端已创建单卡 RTX PRO 6000 实例 pro-79676752f67e，本轮按工业设计优先，在安装依赖期间关机保留；该实例本轮没有产出训练权重。
