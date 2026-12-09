# 瓷白自起立杆的跨仿真试验

[SolidCraft 总装](../../industrial-design/integrated/robot.sc) · [MuJoCo 训练用 MJCF](train.xml) · [PyBullet 用 URDF](robot.urdf) · [回放用 MJCF](showcase.xml)

两个动力学模型来自同一版 14 件 SolidCraft 装配。两只关节的轴线、转动中心和行程共用。视觉模型使用原 CAD 曲面导出的网格；接触采用各段外轮廓按高度切分后的 9 个凸包、脚底中心区域和顶部圆柱。各段质量、局部质心、完整惯性矩从 CAD 实体计算，舵机质量按每只 9 g、原配双臂舵盘按 0.45 g 计。钢配重、打印料实心密度以及紧固件和 IMU 的集中质量都是建模假设。[逐件质量和惯量](mass-properties.json)

| 对应段 | 估算装配质量 | 运动 |
| --- | ---: | --- |
| 足部 | 77.30 g | 自由基座，允许落地、滑动和任意方向翻转 |
| 中杆 | 21.56 g | 距足底 44 mm 的 Y 轴 |
| 顶杆 | 11.23 g | 距足底 94 mm 的局部 X 轴 |

## 冻结策略和跨引擎检验

从先前骨架的策略开始，在这版 CAD 上先用本机 mjlab 做 32 轮 PPO，再在 AutoDL 的 RTX PRO 6000 上用 128 个并行环境训练 48 轮。GPU 阶段共采样 294,912 个环境步、执行 576 次参数更新。用源模型种子 78120～78123 比较 13 个检查点，按成功数、最差单项成绩和最后训练轮次依次排序，冻结第 48 轮。正式跨引擎测试使用另外 8 个种子 53001～53008。[训练记录](../../runs/integrated/mjlab/progress.jsonl) · [检查点选择](../../results/integrated/source-gpu-selection.json) · [冻结权重](../../runs/integrated/policy.npz)

控制周期 20 ms，输入为足部 IMU 朝上方向、足部角速度、前两次舵机指令。训练后将神经网络权重导出，独立的 Bullet 引擎通过同一套 NumPy 推理代码输出两个目标角。Bullet 使用自己的接触求解器与 1 ms 物理步长，源端为 2 ms。向目标施加的力矩受 0.1765 N·m 上限约束，另建模关节阻尼、转子惯量和限位。

每个种子测试前、后、左、右四个方向，分别从已倒地姿态启动，以及从站立受推启动。受推时在顶端软垫中心沿世界水平方向持续施力 0.16 s，随后彻底撤力。底段倾角达到 70°、上段或中段真实接地、倒向落在指定方向的 ±45° 内才记录为倒地。三个杆段随后要同时回到直立 12° 内，角速度低于 2 rad/s，底座接地，并在评估结束前连续站稳至少 1 s。对照组使用完全相同的初始条件和外力，两个舵机目标固定在中位。

## 文件与复现

- `from_cad.py` 从原 CAD 提取曲面、凸包和质量属性并同源生成 MJCF 与 URDF；生成后的文件可直接运行。
- `source_selection.py` 用源模型的开发种子比较 PPO 检查点。目标引擎加载冻结的权重。
- `bullet_eval.py` 在独立 PyBullet 中逐物理步施力并比对舵机动力学。每个试验记录发生接触的部位、姿态、真实力矢量、作用点、命令和恢复判定。
- `render_showcase.py` 将记录的 Bullet 位姿放入 CAD 视觉模型作画。视频箭头取自实际脉冲采样，在撤力时消失。视角和灯光只用于回放。

从项目根目录执行。Bullet 环境需可导入 `pybullet`、`numpy`。MuJoCo 与 mjlab 版本在 `requirements-train.txt` 中。渲染另需 Pillow、FFmpeg 及支持 MuJoCo 离屏渲染的环境。

```sh
python evaluate.py --model simulation/integrated/train.xml --policy runs/integrated/policy.npz --trials 8 --seed 53001 --json results/integrated/mujoco.json
python simulation/integrated/bullet_eval.py --model simulation/integrated/robot.urdf --policy runs/integrated/policy.npz --compare-zero --trials 8 --seed 53001 --jobs 4 --traces results/integrated/traces --output results/integrated/bullet.json
```
