# PlateAlignNet

> **牌正识**：面向中文车牌的检测—矫正—识别课程项目
> 目标架构：YOLOv8 Detection · STN Rectification · LPRNet Recognition · CCPD Benchmark

---

## 1. 项目简介

PlateAlignNet 是一个面向中文车牌识别的课程项目，目标是构建 **"检测 → 矫正 → 识别"** 三阶段级联系统：

- **检测**：YOLOv8n 在 CCPD2019 上完成车牌定位；
- **矫正**：空间变换网络（STN）对倾斜、旋转车牌进行几何矫正；
- **识别**：LPRNet 基于 CTC 损失实现免字符分割的端到端序列识别。

本项目的核心研究切入点是 **STN 矫正模块的系统性消融研究**：计划对比仿射变换与透视变换、定位网络深度、STN 插入位置、端到端联合训练与分阶段训练等设计维度，并分析 CCPD 挑战子集表现；各实验实际完成度以验收证据矩阵为准。

**原定目标指标**：检测 mAP@0.5 ≥ 98%，端到端识别准确率 ≥ 97%。当前端到端准确率为 93.51%；团队决定暂缓继续追逐 97% 指标，本项是未达成的原定目标，不作为本阶段继续训练的验收门槛。

---

## 2. 当前实现

- Streamlit 单图演示界面，默认使用真实 `YOLOv8 → STN → LPRNet` 链路，支持任意车辆图片上传、检测阈值调整、多车牌候选、阶段结果以及 JSON / 图片下载。
- 演示还支持多图批量识别、上传视频按间隔抽帧识别、单帧摄像头拍照、选择 2–3 个 STN 权重并排比较、持久化历史与 CSV 导出，以及展示 `outputs/cases/` 中的案例图。连续实时摄像头流仍是条件性扩展；案例图需事先放入目录，不会由界面自动收集。
- 推理工厂提供 `detect`、`real` 和 `demo` 三种后端；`detect` 使用真实 YOLOv8 检测框，`real` 保留真值框/手工框调试，`demo` 用于无权重演示。
- 已实现 CCPD 数据解析、LPRNet + CTC、仿射/透视 STN、YOLOv8 检测器、端到端训练与统一评估流程。

---

## 3. 目标技术架构

当前项目已实现以下三阶段模型链路：

```text
输入图像
   │
   ▼
┌─────────────┐
│  YOLOv8n    │  车牌检测（边界框）
└─────────────┘
   │
   ▼
┌─────────────┐
│     STN     │  几何矫正（仿射 / 透视）
└─────────────┘
   │
   ▼
┌─────────────┐
│   LPRNet    │  CTC 序列识别
└─────────────┘
   │
   ▼
车牌字符序列
```

---

## 4. 仓库结构

```text
PlateAlignNet/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── 可写进报告或PPT中的思考和问题.md
├── configs/
│   └── demo.toml            # 演示界面与推理参数
├── src/
│   ├── data/                 # CCPD 解析与识别数据集
│   ├── eval/                 # 识别与端到端评估
│   ├── inference/            # 推理协议、流水线、YOLO 与模型适配器
│   ├── models/               # LPRNet、STN 与实验变体
│   ├── train/                # 识别器与端到端训练
│   └── utils/                # 车牌字符表与 CTC 编解码
├── scripts/                  # 演示、训练、评估、归档与报告生成入口
├── ui/app.py                 # Streamlit 页面
├── tests/                    # 单元与验收测试
└── docs/
    ├── DEMO.md               # 演示说明与分阶段验收清单
    ├── 过程性文件/            # 界面模板调研报告
    └── 提交报告/              # 开题报告、进展报告及模板
```

数据集、模型权重和运行输出放在本地 `data/`、`weights/`、`outputs/` 目录；大体积产物可按团队的 Git 策略排除或单独归档。

---

## 5. 环境依赖

真实演示依赖 Python、NumPy、Pillow、Streamlit、PyTorch 和 Ultralytics，版本范围见 `requirements.txt`。

安装演示依赖：

```bash
pip install -r requirements.txt
```

---

## 6. 快速开始

### 6.1 克隆仓库

```bash
git clone https://github.com/your-team/PlateAlignNet.git
cd PlateAlignNet
```

### 6.2 启动演示

当检测和识别权重已准备好时，Streamlit 页面默认加载真实三阶段后端；也可在侧边栏切换到启发式演示后端。标准 Git checkout 不一定包含数据集和权重，请按 [演示说明](docs/DEMO.md) 准备本地文件。单图、批量和视频识别的真实模型路径要求选择 YOLO 自动检测；真值框/手工框仍用于调试。实时连续摄像头流没有纳入当前验收范围。

```bash
python -m pip install -r requirements.txt
python scripts/run_demo.py
```

详细说明见 [`docs/DEMO.md`](docs/DEMO.md)。

### 6.3 检查 LPRNet 结构（可选）

安装与本机环境匹配的 PyTorch 后，可运行网络规格检查和模型规格一致性检查：

```bash
python -m src.models.lprnet_spec
python -m src.models.lprnet
```

这两项检查不等同于真实数据训练或识别评估。

数据解析、识别训练、YOLOv8 训练、挑战子集评估与端到端评估入口分别位于 `src/`、`scripts/` 相应模块中。

---

## 7. Git 协作规范

### 7.1 首次配置（每人一次）

```bash
git config --global user.name "你的名字"
```

```bash
git config --global user.email "你的邮箱"
```

### 7.2 首次克隆仓库

```bash
git clone https://github.com/your-team/PlateAlignNet.git
```

### 7.3 日常拉取最新代码（每次开工前）

```bash
git pull origin main
```

### 7.4 查看当前修改状态

```bash
git status
```

### 7.5 添加修改到暂存区

```bash
git add .
```

### 7.6 提交修改

```bash
git commit -m "feat: 完成 STN 仿射变换模块"
```

提交信息建议遵循 `type: 描述` 格式，type 可选：`feat` / `fix` / `docs` / `refactor` / `exp`（实验）。

### 7.7 推送到远程仓库

```bash
git push origin main
```

### 7.8 创建功能分支（推荐，避免直接改 main）

```bash
git checkout -b feature/stn-rectification
```

### 7.9 切换回主分支

```bash
git checkout main
```

### 7.10 合并功能分支

```bash
git merge feature/stn-rectification
```

### 7.11 推送功能分支到远程

```bash
git push origin feature/stn-rectification
```

### 7.12 冲突处理流程

查看冲突文件：

```bash
git status
```

手动编辑冲突文件后，重新添加：

```bash
git add 冲突文件路径
```

完成合并提交：

```bash
git commit -m "merge: 解决 STN 分支冲突"
```

### 7.13 撤销未提交的修改

```bash
git checkout -- 文件路径
```

### 7.14 查看提交历史

```bash
git log --oneline --graph
```

### 7.15 协作约定

- `main` 分支保持可运行，不直接提交实验性代码；
- 每位成员在自己的 `feature/xxx` 分支开发，完成后发起 Pull Request；
- 提交前应运行 `python -m unittest discover -s tests -v`；若已安装 pytest，也可运行 `python -m pytest tests/`；
- 权重文件、数据集、日志不进入 Git，已在 `.gitignore` 中忽略。

---

## 8. 文档索引

|      文档      |                                                                路径                                                                | 说明                                                               |
| :------------: | :--------------------------------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------- |
|    演示说明    |                                                   [`docs/DEMO.md`](docs/DEMO.md)                                                   | 当前演示实现、启动方法、接口扩展与验收清单                         |
|    开题报告    |                                         `docs/提交报告/人工智能导论_开题报告.doc` / `.pdf`                                         | 课程项目开题材料                                                   |
|    进展报告    |                    [`docs/提交报告/人工智能导论_进展报告.md`](docs/提交报告/人工智能导论_进展报告.md) / `.docx`                    | 项目进展与阶段性结果；未完成项和暂缓目标以最新报告及验收证据为准 |
|    报告模板    |                                           `docs/提交报告/人工智能导论_进展报告模板.doc`                                            | 进展报告模板                                                       |
|    调研报告    | [`docs/过程性文件/PyQt5_Streamlit车牌识别界面开源模板调研报告.md`](docs/过程性文件/PyQt5_Streamlit车牌识别界面开源模板调研报告.md) | PyQt5 / Streamlit 界面模板调研                                     |
| 思考与问题记录 |                               [`可写进报告或PPT中的思考和问题.md`](可写进报告或PPT中的思考和问题.md)                               | 开发过程中的问题、技术思考及修改记录                               |

---

## 9. 当前状态

| 模块                                  | 当前状态                               |
| :------------------------------------ | :------------------------------------- |
| Streamlit 交互演示与统一推理接口      | 已实现单图、批量、视频抽帧、权重对比、历史/CSV 和案例画廊；摄像头为单帧拍照 |
| 字符表、CTC 编解码、LPRNet 结构与模型 | 已实现并具有训练权重                  |
| CCPD 数据解析与识别数据集             | 已实现                               |
| YOLOv8 检测器、真实 STN、模型推理适配 | 已接入推理工厂与 Streamlit 界面          |
| 正式训练、统一评估与消融实验          | 已实现训练/评估入口；各实验完成状态及缺失证据以 `outputs/experiment_matrix.md` 和验收归档为准 |

---

## 10. 参考文献

1. Xu Z, Yang W, Meng A, et al. Towards end-to-end license plate detection and recognition: A large dataset and baseline. ECCV, 2018.
2. Zherzdev S, Gruzdev A. LPRNet: License plate recognition via deep neural networks. arXiv:1806.10447, 2018.
3. Jaderberg M, Simonyan K, Zisserman A, et al. Spatial transformer networks. NeurIPS, 2015.
4. Xiong W, Cao L, Yan D, et al. License plate recognition methodology in complex scenarios based on CSCM-YOLOv8 and CSM-LPRNet. PLoS One, 2026.
5. Deep learning algorithms for license plate recognition: A review. Neural Networks, 2026.

---

## 11. License

本项目采用 MIT License，详见 `LICENSE` 文件。
