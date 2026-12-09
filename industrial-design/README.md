# 三节自起立杆 · 工业设计

这台桌面机器人站直高 148 mm。瓷白方案把下段做成圆角方足，中、上段逐渐收窄。正面两枚钴蓝轴环分处相邻的两个面，对应互相垂直的两根舵机轴。顶部的横向圆头是倒地时的触地点，适合单独用深灰色弹性料打印。

**当前可装 SG90 的瓷白模型** · [SolidCraft 原生总装](integrated/robot.sc) · [实际建模预览](integrated/upright.png) · [关节检修视图](integrated/service.png) · [打样与装配](integrated/README.md)。此版重新设计三段承力壳，内置舵机和配重，并从正式 CAD 导出训练、跨仿真和展示几何。

![瓷白款桌面 FDM 外观意向，右侧为开背外壳和 SG90](fdm-concept.png)

## 查看造型

| 文件 | 可查看的内容 |
| --- | --- |
| [瓷白 SolidCraft 造型装配](porcelain/porcelain.sc) · [STEP](porcelain/porcelain.step) | 在 SolidCraft 中旋转整机，也可以分别驱动下方 Y 轴和上方局部 X 轴，观察壳面和关节之间的留空。 |
| [瓷白方案效果图](porcelain-concept.png) | 对照站立和接触桌面时的轮廓。 |
| [烟透配色效果图](smoke-concept.png) · [SolidCraft](smoke/smoke.sc) | 备选配色保留蓝色舵机可见，以橙色标出顶端触点。 |

## 1∶1 外观手板

[下载单件手板 STL](porcelain/form-study.stl) · [弯折造型预览](porcelain/porcelain-bent.png) · [手板切片记录](porcelain/form-study-verification.json)

如先看桌面上的实际比例，可用单色料直接打印直立手板。手板约 56.1 × 56.1 × 148 mm，内部连成一体，用于观察轮廓和手感。验证时瓷白 PETG 采用 0.4 mm 喷嘴、0.2 mm 层高、10% 填充、3 mm 边裙与自动支撑，含支撑约 47.5 g。能安装舵机的分件见下方。

## 前期骨架上的 FDM 配合样件

[打开 SolidCraft 打样装配](print/print-fit.sc) · [STEP](print/print-fit.step) · [装配预览](print/print-fit.png) · [打印清单与装配说明](print/打印说明.md) · [STL 打样包](sg90-fdm-shells.zip)

样件按实际舵机座、舵盘、钢配重和两条偏心支撑臂设计。前侧壳面包覆机构，背侧为拆装和出线留口。造型效果图表达目标比例和表面处理，实际打印以装配预览及 STL 为准。打印文件均用毫米。材质暂定暖白 PETG、钴蓝 PETG 和深灰 TPU 95A。

两根轴的中心高度分别是 44 和 94 mm，下方承力足框为 56 × 56 mm。顶端做成一根有两个定位柱的硬芯，两端各套一只软套，安装后维持原有 R6 外廓。工程打样装配保留舵机安装耳、舵盘中心螺钉和线束的操作空间。首件装配需量测实际批次舵机、螺钉和打印孔位。带壳的质量、接触摩擦和四向起立仍待实测与重新仿真。
