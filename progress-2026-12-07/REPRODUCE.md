# 复算和运行入口

在本版日期目录下运行以下命令。第一条只依赖 Python 与 NumPy，从 802 对逐回合文件核查原始步数、规划轮数、首达、末态、驻留及汇总。第二条需要 PyTorch 与 pytest，验证张力流的因果接口及梯度。

~~~text
python verify_results.py
python -m pytest -q general_jepa/tests/test_tension_flow.py
~~~

压缩包按原结果目录结构保存 JSON 与 NPZ。完整 PushT 为 768 对，FourRoom 发布预算暂停记录为 6 对，FourRoom 减预算小测为 28 对。将它解压到 `general_jepa/results/tension_standard_20261207`，即可与结构化协议和汇总并排读取。每个 JSON 包含候选选出后的代价、逐接收创新、读取秩、工作态幅度和干预指标。NPZ 保存环境状态、原始命令、实际动作、每步成功标记及工作态，不含评估或训练图像。 [结果包](general_jepa/results/tension_standard_20261207/CASE_TRACES.zip) · [可独立运行的复算](verify_results.py)

## 资产与先验约定

| 依赖 | 工作区入口及发布资产 |
|---|---|
| 冻结 PushT LeWM | `gile_lewm.py` 经帮助模块加载 `research_sources_2026-10-22/lewm_assets/model/{config.json,weights.pt}`，上游源码放在 `research_sources_2026-11-03/lewm_representation/code`。保留已测的 camera 环境参数和 Pymunk7 显式适配。 [加载与动作归一化](runs/prbd_lewm_tension_20261130/gile_lewm.py) · [发布权重](https://huggingface.co/quentinll/lewm-pusht) · [作者代码](https://github.com/lucas-maes/le-wm) |
| PushT 离线与留出 | PhysiCalWorld `shard_00.tar` 训练分片和 H-JEPA 发布的 `pusht_expert_val.h5` 分开使用。评估面板构建脚本复现 21 个首段及前 11 个次段，得到 32 个固定起点/目标。自然轨迹清单保留排除的 Stage 0 来源。训练提取器读取 `general_jepa/results/stage0/pusht_development_sources.npz` 的 `source_ids`，可从本版 `data/pusht_raw.json` 的 `prior_development_ids_excluded` 重建这项排除元数据。 [面板构建](general_jepa/prepare_pusht_32.py) · [训练分片](https://huggingface.co/datasets/physical-world/physical-world-dataset-release/resolve/main/tar/pusht/rollouts/shard_00.tar) · [发布数据卡](https://huggingface.co/datasets/jepa-world-models/h-jepa/blob/main/README.md) |
| 冻结 FourRoom 与环境 | 工作区 `runs/prbd_fourroom_preflight_20261202/assets` 存放 `fourroom_lewm_object.ckpt`、`normalizer.pt` 与 50 个发布任务。环境沿用 `runs/prbd_lewm_tension_20261130/benchmark_runtime/H-JEPA` 的发布实现。 [宿主适配](runs/prbd_lewm_tension_20261130/fourroom_host.py) · [发布环境](https://github.com/kevinghst/H-JEPA) · [seed42 权重与动作统计](https://huggingface.co/jepa-world-models/h-jepa/tree/main/fourroom/fourroom_lewm/seed42) |
| FourRoom 离线与留出 | 自然训练样本来自 `fourroom_tp35_d1_probing.h5` 的源 150–599。前 150 源与 probing 验证重复。50 个正式闭环任务由环境适配器单独读取。 [训练源清单](general_jepa/results/tension_standard_20261207/data/fourroom.json) · [基准发布说明](https://huggingface.co/datasets/jepa-world-models/h-jepa#fourroom-distractors) |

本版保存两份各自拟合的适配器 `model.pt`、学习状态、坐标尺度和超参数。无需把发布的冻结权重或数据复制进 Git。使用工作区现有的兼容 PyTorch/torchvision/transformers、H-JEPA 或 PushT 环境，可沿同一路径复跑。原运行清单的绝对路径只用于定位来源。

## 使用已有资产执行

对每个宿主运行相同的 `stage2_train.py` 和 `stage3_eval.py`。运行数据提取时用包含 NumPy、imagecodecs 与 PyTables 等所需解码依赖的环境。原运行环境中，PushT 冻结模型使用 camera，FourRoom 使用单独的 H-JEPA 环境。下列命令从本版日期目录执行，指定未使用的输出目录。

~~~text
python -m general_jepa.stage2_data --help
python -m general_jepa.stage2_train --task pusht --packet FIT_CACHE.pt --output NEW_FIT --device cuda
python -m general_jepa.stage3_eval --task pusht --checkpoint NEW_FIT/model.pt --output NEW_EVAL --device cuda
python -m general_jepa.stage3_eval --task fourroom --checkpoint FOURROOM_FIT/model.pt --output NEW_LOCAL --local-fourroom-smoke --gradient-chunk 32 --device cuda
~~~

FourRoom 正式复跑使用同一命令并去掉 `--local-fourroom-smoke`，保留原生 200 候选、至多 90 梯度更新。小测在独立输出目录固定四个任务和 32 候选、20 更新。原生规划发布用单帧，本版诊断用冻结检查点训练支持的三帧窗口。小测文件和全量暂停文件均保留各自协议。 [共用评估器](general_jepa/stage3_eval.py) · [本地小测协议](general_jepa/results/tension_standard_20261207/fourroom_local_smoke/PROTOCOL.json)
