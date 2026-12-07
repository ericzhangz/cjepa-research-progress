# 真实观察锚定与接纳创新递归：PushT 开发试验

本报告记录一个固定候选的实现、真实数据训练、固定前缀干预和本地闭环。该候选沿用 LeWM 的编码器、动作编码及预测器；这里的递归状态是一项可检验的计算选择，不据此宣称已实现潜意识持续、中枢调控或长程泛化。完整协议在 RECURRENT_TRAINING_PROTOCOL.json（原工作区资料）。

## 1. 与前一版的具体关系

先前三臂的积分状态累计的是被滤掉的 $K(s-p)=s-z$，只通过 $g-u$ 改规划评分；同一积分权重、真实前缀和候选下把读取的 $u$ 清零，17 个混合根首选都不变。本候选在事实到达前以 $L_\theta(p_t,g,u_{t-1})$ 形成同一个低秩场，事实到达后接收 $z_t=s_t-K_t(s_t-p_t)$，再以被接纳修正 $z_t-p_t$ 更新 $u_t=0.8u_{t-1}+0.2(z_t-p_t)$。规划用真实目标 $g$ 和同一场评估路径，不再使用 $g-u_t$；候选只读公共状态。

模型是原生三帧短窗加一个192维递归向量，不是单张量无历史系统。真实观察更新才提交公共状态；原生动作条件私有 rollout 不回写。未来图像和真实候选结果仅用于离线监督/事后评价，部署不得读取训练采集时的专家候选。$L$ 的三个输入分别采用无仿射 LayerNorm，再经 `576→64→1536`；$r=8$，可训练参数 136,768。$u=0$ 的归一化结果精确为0，数值导数有限；独立 LayerNorm 可能削弱 $u$ 的幅值信息，近零尺度也受默认 epsilon 影响。

方向正则采用各非对角列余弦平方的均值，不把 $L^\top L$ 的对角项约束为1；另采用 $\operatorname{ReLU}(\|L\|_F-\sqrt8)^2$ 的软上限，两项系数均为0.01。上限沿用旧 rank-8 单位正交目标的总范数尺度，但不是最优值证明；零列可避开余弦惩罚，不能据此保证非塌缩。

## 2. 训练来源、固定协议和检查

采集使用16条 `PUSHT_COMPACT.pt` fit 轨迹，各取 raw0、raw10、raw20，共48个真实根；每根从重放物理状态实际执行8个25步动作序列，共384条分支。候选0使用该源轨迹的实际后续动作，另外7条为固定规则扰动；候选0在48/48根实际成功与目标取该轨迹 raw25 有关，**只供离线训练数据构造，不给部署评估**。根与目标、前缀和动作的公开数据、逐步物理结果及来源分别保存；未补采或按标签筛选。数据检查报告48根中45根为先前未成功且有成功/失败候选的混合根（raw0/10/20分别16/15/14）；2根前缀已首达。归档前缀状态最大差0.00003052、真实续行最大差0.00064087；未记录的内部接触缓存仍不能直接核验。采集协议（原工作区资料） · 逐根清单（原工作区资料） · 数据核查（原工作区资料）

256次 Adam 更新、学习率1e−4，冻结 LeWM；原定 raw0 和多笔历史根逐步交替各128次。root10/20 具有2或4次真实接收；训练将预测、接收和 $u$ 的多步图保留到反向传播。若前缀已成功或候选无成功/失败混合，该次排序损失为0、仍计算真实物理损失，不依标签替换该根。每步另用4条源 fit 轨迹片段，经过3次真实接收后，用5个已执行动作的真实后继编码计算 H1–H5 MSE；取该片段终点作事后目标重标。损失为同根真实成败对排序 + 物理MSE + 观察锚定MSE + 两项0.01权重正则。

- raw0：128次更新，128次有可计算排序，0次前缀已成功；首笔工作态梯度范数均值 0.010106。
- history：128次更新，120次有可计算排序，7次前缀已成功；首笔工作态梯度范数均值 0.010387。
- 末32步：排序、物理MSE、锚定、未加权列余弦、未加权范数上限项均值分别为 11.318361、0.666111、0.00001805、0.005542、0.000000。不同损失的数值量纲不同，不能直接据数值判定梯度主导。
- PyTorch 报告峰值 allocated 为 141,773,312 bytes；这是 PyTorch 分配值，不是显卡总占用峰值。训练和评估使用本机 `camera` 环境 CUDA，显存占用上限设为75%。

模型数学、零输入、真实状态两次接续、列方向正则及其零列边界、训练图和同权重干预共13项测试通过；其中两笔真实接收的测试使用可微测试替身，不代表真实任务收益。训练逐步数据（原工作区资料） · 测试（原工作区资料） · 训练路径测试（原工作区资料） · 干预测试（原工作区资料）

## 3. 同一权重、同一真实前缀与候选的 u 干预

旧8个开发任务的第二次规划真实前缀各重放，固定最后一次接收之前的真实图像、动作、先验、目标与已执行的16条候选，比较：完整；最后一次接收前将传入 $u$ 置零并正常更新；同样置零但规划时固定使用完整臂的接收后 $u$（用于隔离接收位置的混合干预）；保持完整接收、仅规划读出时置零。相同权重、公开事实和目标，候选只读。候选标签来自此前实际物理分支；排除此前已首达或16候选非混合标签的根。

| h | 全部根中接收前非零 u | 有效混合根 | 接收场差 RMS 均值（全部根） | 接收 z 差 RMS 均值（全部根） | 四条件首选变化 | 四条件成功—失败对正确数 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0/8 | 8/8 | 0.000000 | 0.000000 | 0/8 | 290/335 |
| 15 | 8/8 | 7/8 | 0.008652 | 0.001177 | 0/7 | 323/396 |
| 25 | 8/8 | 2/8 | 0.008816 | 0.000820 | 0/2 | 52/88 |

h=5 的最后一次接收是本活动首次接收，接收前 $u=0$，因此8根不能用于检验此前 $u$ 对该次接收的作用；其接收后 $u$ 仍可用于规划读出对照。h=15、25 的8根接收前 $u$ 均非零；扣除已成功与非混合根后仅7、2根。三种置零条件在17个有效根的首选与完整条件相同，合计成功—失败对排序均为665/819；分数并非逐项相同。候选对非独立回合；固定根/固定候选的清零也不是完整闭环关闭 $u$。

[固定根四条件与逐候选分数](RECURRENT_FIXED_ROOT.json) · [按h与有效根汇总](RECURRENT_FIXED_ROOT_BY_H.json)

## 4. 50步真实闭环与既有参照

同一批历史开发任务、每5步真实观察、CEM 128候选/15轮/13精英、seed 0；h是执行多少环境步再重规划。纯欧氏路径及原静态锚定场来自上一轮同任务的既有记录；候选预算相同，但三个方法的参数数目、评分与单次计算不同，不能声称严格等算力。首达是50步内曾成功，末态是 raw50 成功；持续成功要求从首达到raw50每步成功（raw50才首达仅有一个成功时刻）。

| h | 纯欧氏：首达/末态/持续 | 旧静态锚定：首达/末态/持续 | 新递归场：首达/末态/持续 |
|---:|---|---|---|
| 5 | 7/3/0 | 6/5/0 | 7/4/1 |
| 15 | 6/3/1 | 6/5/0 | 6/4/1 |
| 25 | 6/6/0 | 6/6/0 | 6/6/1 |

所有数字分母为8。新场在 h=25 的6次首达均发生在第一次25步计划执行期间、第二次规划之前；h=15为5/6，h=5为1/7。期间每5步仍接收事实，但本段动作已由首次规划决定，不能将这些首达归因给后续接收或 $u$。与纯欧氏/旧静态场对比，每组首次规划第一轮128候选各8/8相同；新场首个实际动作在每个h下相对纯欧氏有2/8根不同、相对旧静态场有8/8根不同。闭环一旦分叉，后续三臂观察和事实不再相同。

| h | episode | 新场首达步 / raw50成功 / 持续成功 | 纯欧氏首达步 / raw50成功 | 旧静态场首达步 / raw50成功 |
|---:|---:|---|---|---|
| 5 | 0 | 14 / 否 / 否 | 14 / 否 | 14 / 是 |
| 5 | 1 | 14 / 是 / 是 | 15 / 否 | — / 否 |
| 5 | 2 | 13 / 否 / 否 | 13 / 否 | 14 / 否 |
| 5 | 3 | 13 / 是 / 否 | 11 / 是 | 11 / 是 |
| 5 | 4 | 6 / 是 / 否 | 6 / 是 | 6 / 是 |
| 5 | 5 | 5 / 是 / 否 | 5 / 是 | 5 / 是 |
| 5 | 6 | — / 否 / 否 | — / 否 | — / 否 |
| 5 | 7 | 16 / 否 / 否 | 16 / 否 | 10 / 是 |
| 15 | 0 | 19 / 是 / 是 | 19 / 是 | 18 / 是 |
| 15 | 1 | — / 否 / 否 | — / 否 | — / 否 |
| 15 | 2 | 15 / 否 / 否 | 15 / 否 | 16 / 是 |
| 15 | 3 | 11 / 是 / 否 | 11 / 是 | 11 / 是 |
| 15 | 4 | 6 / 否 / 否 | 6 / 否 | 6 / 否 |
| 15 | 5 | 5 / 是 / 否 | 5 / 是 | 5 / 是 |
| 15 | 6 | — / 否 / 否 | — / 否 | — / 否 |
| 15 | 7 | 12 / 是 / 否 | 12 / 否 | 13 / 是 |
| 25 | 0 | 22 / 是 / 否 | 22 / 是 | 19 / 是 |
| 25 | 1 | — / 否 / 否 | — / 否 | — / 否 |
| 25 | 2 | 15 / 是 / 否 | 15 / 是 | 16 / 是 |
| 25 | 3 | 11 / 是 / 否 | 11 / 是 | 11 / 是 |
| 25 | 4 | 6 / 是 / 否 | 6 / 是 | 6 / 是 |
| 25 | 5 | 5 / 是 / 是 | 5 / 是 | 5 / 是 |
| 25 | 6 | — / 否 / 否 | — / 否 | — / 否 |
| 25 | 7 | 12 / 是 / 否 | 12 / 是 | 13 / 是 |

全部闭环逐回合及轨迹（原工作区资料） · 首轮动作与参照逐根核查（原工作区资料） · [上一轮三臂报告](REPORT.md)

## 5. 范围与可复现材料

新的训练轨迹与8个评估根来自不同数据资产；两者均与既有 LeWM 预训练来源相关，未穷举跨资产近重复，8根也已用于历史开发，不能称独立正式基准。目标来自源轨迹后25步的目标图，训练标签由实际分支给出；没有给部署端候选真值。真实环境恢复核查不涵盖所有物理引擎缓存。零状态干预只覆盖固定16候选子集，不能推断全部候选或整条闭环因果作用。

接纳创新更新和 $u\to L$ 路径已经被实现并训练，已验证的只是接口、梯度、有限候选判断与这24个闭环；是否形成超出历史递归的任务持续计算、长期目标效用及涌现调控，仍需另行检验。低秩正交补提交观察只是潜编码关系，不保证状态在编码流形或所有维度均无误。

预注册训练协议（原工作区资料） · [新模型](recurrent_geometry.py) · 训练脚本（原工作区资料） · 固定根干预（原工作区资料） · 按h汇总脚本（原工作区资料） · 闭环脚本（原工作区资料） · 闭环审计脚本（原工作区资料） · 训练日志（原工作区资料） · 训练权重（原工作区资料）

## 代码附录

以下为本轮核心、训练、评估与测试的原文件全文；LeWM 宿主和环境依赖的完整原始代码另见 [上一轮报告](REPORT.md) 所列依赖以及 [此前完整几何报告](../activity_jepa_geometry_pusht_20261206/REPORT.md) 的原生宿主附录。

### recurrent_geometry.py

```python
"""Observation-anchored field conditioned on an accepted-innovation state.

The module contains no host or training-data logic.  A caller must commit only
real observations and must not write private candidate predictions as facts.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class RecurrentGeometry(nn.Module):
    def __init__(self, dim=192, rank=8, hidden_dim=64, retention=0.8):
        super().__init__()
        if dim < 1 or rank < 1 or hidden_dim < 1:
            raise ValueError("dim, rank and hidden_dim must be positive")
        if not 0 <= retention <= 1:
            raise ValueError("retention must lie in [0, 1]")
        self.dim = dim
        self.rank = rank
        self.retention = retention
        self.field = nn.Sequential(
            nn.Linear(3 * dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim * rank),
        )

    def basis(self, state, goal, work):
        """Independently normalize each input; zero work contributes zeros.

        Layer norm's epsilon is PyTorch's numerical default.  The non-affine
        form keeps an exactly zero work input zero, with no learned offset.
        """
        norm = lambda x: F.layer_norm(x, (self.dim,))
        inputs = torch.cat((norm(state), norm(goal), norm(work)), dim=-1)
        return self.field(inputs).unflatten(-1, (self.dim, self.rank)) / math.sqrt(self.dim)

    def correction(self, prior, observed, goal, work):
        """Return K(s-p), with K formed before this observation arrives."""
        basis = self.basis(prior, goal, work)
        transpose = basis.transpose(-2, -1)
        eye = torch.eye(self.rank, device=prior.device, dtype=prior.dtype)
        rhs = transpose @ (observed - prior).unsqueeze(-1)
        return (basis @ torch.linalg.solve(eye + transpose @ basis, rhs)).squeeze(-1)

    def receive(self, prior, observed, goal, work):
        """Return (real committed state, next work, filtered innovation)."""
        filtered = self.correction(prior, observed, goal, work)
        committed = observed - filtered
        accepted = committed - prior
        next_work = self.retention * work + (1 - self.retention) * accepted
        return committed, next_work, filtered

    def potential(self, predicted, goal, work):
        """Evaluate the same field around the true goal; no goal shift."""
        difference = predicted - goal
        basis = self.basis(predicted, goal, work)
        directional = basis.transpose(-2, -1) @ difference.unsqueeze(-1)
        return 0.5 * (difference.square().sum(-1) + directional.square().sum((-2, -1)))

    def cost(self, predictions, goal, work):
        """Score all candidate steps while treating the passed work as read-only."""
        expanded_goal = goal.unsqueeze(-2).expand_as(predictions)
        expanded_work = work.unsqueeze(-2).expand_as(predictions)
        value = self.potential(predictions, expanded_goal, expanded_work)
        return value[..., -1] + 0.2 * value[..., :-1].sum(-1)


def basis_regularizers(basis, *, frobenius_limit, eps=1e-6):
    """Return off-diagonal cosine penalty and soft Frobenius-limit penalty.

    The cap must be specified by the training protocol. Zero columns contribute
    zero cosine: this penalty alone does not prevent zero-column collapse.
    """
    if frobenius_limit <= 0:
        raise ValueError("frobenius_limit must be positive")
    rank = basis.shape[-1]
    unit = F.normalize(basis, dim=-2, eps=eps)
    gram = unit.transpose(-2, -1) @ unit
    if rank > 1:
        off_diagonal = ~torch.eye(rank, dtype=torch.bool, device=basis.device)
        cosine = gram[..., off_diagonal].square().mean()
    else:
        cosine = basis.sum() * 0
    norm = torch.linalg.matrix_norm(basis, ord="fro", dim=(-2, -1))
    cap = F.relu(norm - frobenius_limit).square().mean()
    return cosine, cap
```

### train_recurrent.py

```python
"""One fixed training run on real disjoint-source PushT branches and trajectories."""
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from recurrent_geometry import RecurrentGeometry, basis_regularizers

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
from lewm_context import LatentContext

DATA = HERE / "independent_branches_20261206" / "public"
COMPACT = WORK / "activity_jepa_convex_pusht_20261205" / "PUSHT_COMPACT.pt"
FIT_IDS = (3, 7, 8, 9, 10, 12, 19, 20, 26, 27, 30, 35, 37, 38, 41, 44)


def load_roots(host):
    """Cache only legal prefix/goal encodings; branch RGB never enters the model."""
    if not (DATA.parent / "manifest.json").is_file():
        raise FileNotFoundError("The independent branch collection has not completed its manifest")
    data = {"raw0": [], "history": []}
    for episode in FIT_IDS:
        for raw in (0, 10, 20):
            path = DATA / f"ep{episode:03d}_root{raw:02d}.npz"
            with np.load(path, allow_pickle=False) as sample:
                prefix = sample["prefix_rgb"].copy()
                goal = sample["goal_rgb"].copy()
                prefix_actions = sample["prefix_actions"].copy()
                candidates = sample["candidate_actions"].copy()
                labels = sample["candidate_success"].copy()
                prefix_hit = bool(sample["prefix_hit"])
                if int(sample["episode"]) != episode or int(sample["root"]) != raw:
                    raise ValueError(f"Root identity mismatch: {path}")
            if (prefix.shape[0] != raw // 5 + 1 or prefix_actions.shape != (raw // 5, 10)
                    or candidates.shape != (8, 5, 10) or labels.shape != (8,)):
                raise ValueError(f"Unexpected root shape: {path}")
            with torch.no_grad():
                obs = host.encode_rgb(prefix).detach()
                target = host.encode_rgb(goal[None]).detach()
            data["raw0" if raw == 0 else "history"].append({
                "episode": episode, "root": raw, "obs": obs, "goal": target,
                "actions": torch.as_tensor(prefix_actions, device=target.device),
                "candidates": torch.as_tensor(candidates, device=target.device),
                "labels": torch.as_tensor(labels, device=target.device, dtype=torch.bool),
                "prefix_hit": prefix_hit,
            })
    if len(data["raw0"]) != 16 or len(data["history"]) != 32:
        raise ValueError("Expected all 48 predeclared real roots")
    return data


def receive_sequence(model, host, observations, actions, goal, *, track_first=False):
    """End-to-end real receipt: no detach through work, field, or predictor."""
    if observations.shape[1] != actions.shape[1] + 1:
        raise ValueError("Every committed action needs exactly one subsequent real observation")
    context = LatentContext.start(observations[:, 0], host.history_length)
    work = torch.zeros_like(observations[:, 0])
    anchors, cosines, caps = [], [], []
    first_work = None
    for index, action in enumerate(actions.unbind(1)):
        prior = context.prior(action, host.predict)
        basis = model.basis(prior, goal, work)
        cosine, cap = basis_regularizers(basis, frobenius_limit=math.sqrt(8))
        observation = observations[:, index + 1]
        committed, work, _ = model.receive(prior, observation, goal, work)
        if track_first and index == 0:
            work.retain_grad()
            first_work = work
        anchors.append((committed - observation).square().mean())
        cosines.append(cosine)
        caps.append(cap)
        context = context.commit(action, committed)
    return context, work, anchors, cosines, caps, first_work


def ranking_loss(model, host, row):
    context, work, _, _, _, _ = receive_sequence(
        model, host, row["obs"].unsqueeze(0), row["actions"].unsqueeze(0), row["goal"])
    labels = row["labels"]
    eligible = not row["prefix_hit"] and bool(labels.any()) and bool((~labels).any())
    if not eligible:
        return next(model.parameters()).sum() * 0.0, False
    count = len(row["candidates"])
    predictions = context.repeat_interleave(count).rollout(row["candidates"], host.predict)
    scores = model.cost(predictions, row["goal"].expand(count, -1), work.expand(count, -1))
    return F.softplus(scores[labels, None] - scores[None, ~labels]).mean(), True


def physics_loss(model, host, rows, rng):
    observations, actions = [], []
    for row in rng.sample(rows, 4):
        index = rng.randrange(len(row["latents"]) - 8)
        observations.append(row["latents"][index:index + 9])
        actions.append(row["actions"][index:index + 8])
    observations = torch.stack(observations).to(host.action_mean.device)
    actions = torch.stack(actions).to(host.action_mean.device)
    goal = observations[:, -1].detach()
    context, _, anchors, cosines, caps, first_work = receive_sequence(
        model, host, observations[:, :4], actions[:, :3], goal, track_first=True)
    predictions = context.rollout(actions[:, 3:], host.predict)
    mse = (predictions - observations[:, 4:].detach()).square().mean()
    return mse, torch.stack(anchors).mean(), torch.stack(cosines).mean(), torch.stack(caps).mean(), first_work


def main():
    from gile_lewm import make_host
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("This fixed local protocol requires CUDA")
    torch.cuda.set_per_process_memory_fraction(0.75)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    rng = random.Random(0)
    host = make_host("pusht", "cuda").eval().requires_grad_(False)
    roots = load_roots(host)
    corpus = torch.load(COMPACT, map_location="cpu", weights_only=False)
    physics_rows = [item for item in corpus["episodes"] if item["episode"] in FIT_IDS]
    if len(physics_rows) != 16 or set(corpus["fit_ids"]) != set(FIT_IDS):
        raise ValueError("Physical supervision must use exactly the 16 predeclared fit trajectories")
    model = RecurrentGeometry().to("cuda")
    initial_path, final_path, log_path = (HERE / name for name in
        ("RECURRENT_INITIAL.pt", "RECURRENT_FINAL.pt", "RECURRENT_TRAIN.jsonl"))
    for path in (initial_path, final_path, log_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite a previous training output: {path}")
    torch.save({"state": model.state_dict(), "steps": 0}, initial_path)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    with log_path.open("x", encoding="utf-8") as log:
        for step in range(1, 257):
            group = "raw0" if step % 2 else "history"
            row = rng.choice(roots[group])
            ranking, eligible = ranking_loss(model, host, row)
            mse, anchor, cosine, cap, first_work = physics_loss(model, host, physics_rows, rng)
            loss = ranking + mse + anchor + 0.01 * cosine + 0.01 * cap
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if first_work.grad is None or not torch.isfinite(first_work.grad).all():
                raise FloatingPointError("Missing or nonfinite gradient through the first real work update")
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            record = {
                "step": step, "sample_group": group, "episode": row["episode"], "root": row["root"],
                "prefix_hit": row["prefix_hit"], "success_count": int(row["labels"].sum()),
                "ranking_eligible": eligible, "rank": float(ranking.detach()), "physical_mse": float(mse.detach()),
                "observation_anchor": float(anchor.detach()), "cosine_unweighted": float(cosine.detach()),
                "frobenius_cap_unweighted": float(cap.detach()), "grad_l2_before_clip": float(grad),
                "first_work_grad_l2": float(first_work.grad.norm()),
                "cuda_peak_allocated": torch.cuda.max_memory_allocated(),
            }
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if step in (1, 64, 128, 192, 256):
                print(json.dumps(record), flush=True)
    torch.save({"state": model.state_dict(), "steps": 256}, final_path)
    print(json.dumps({"status": "COMPLETED", "updates": 256}), flush=True)


if __name__ == "__main__":
    main()
```

### evaluate_recurrent_fixed_root.py

```python
"""Same-weight factual-receipt and planning-read state interventions."""
import importlib.util
import json
import sys
from pathlib import Path

import torch

from recurrent_geometry import RecurrentGeometry

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
from lewm_context import LatentContext


def interventions(model, host, row):
    """Hold all past facts and the pre-last-receipt latent context fixed."""
    observations = row["obs"].unsqueeze(0)
    actions = torch.cat(row["actions"], dim=0).unsqueeze(0)
    goal = row["goal"]
    if actions.shape[1] < 1 or observations.shape[1] != actions.shape[1] + 1:
        raise ValueError("Fixed root must contain a real last arrival")
    context = LatentContext.start(observations[:, 0], host.history_length)
    work = torch.zeros_like(observations[:, 0])
    for index, action in enumerate(actions.unbind(1)):
        prior = context.prior(action, host.predict)
        observation = observations[:, index + 1]
        if index + 1 < actions.shape[1]:
            state, work, _ = model.receive(prior, observation, goal, work)
            context = context.commit(action, state)
            continue
        full_basis = model.basis(prior, goal, work)
        zero_basis = model.basis(prior, goal, torch.zeros_like(work))
        full_state, full_work, _ = model.receive(prior, observation, goal, work)
        zero_state, zero_work, _ = model.receive(prior, observation, goal, torch.zeros_like(work))
        full_context = context.commit(action, full_state)
        zero_context = context.commit(action, zero_state)
        conditions = {
            "full": (full_context, full_work),
            "receive_zero_propagated": (zero_context, zero_work),
            "receive_zero_hold_full_post_work": (zero_context, full_work),
            "planning_read_zero": (full_context, torch.zeros_like(full_work)),
        }
        return conditions, {
            "incoming_u_rms": float(work.square().mean().sqrt()),
            "full_post_u_rms": float(full_work.square().mean().sqrt()),
            "zero_post_u_rms": float(zero_work.square().mean().sqrt()),
            "basis_difference_rms": float((full_basis - zero_basis).square().mean().sqrt()),
            "receipt_difference_rms": float((full_state - zero_state).square().mean().sqrt()),
        }
    raise RuntimeError("The final real arrival was not reached")


@torch.no_grad()
def measure(model, host, row):
    conditions, diagnostics = interventions(model, host, row)
    labels = row["labels"]
    valid = not row["prefix_hit"] and bool(labels.any()) and bool((~labels).any())
    count = len(row["candidates"])
    output = {}
    for name, (context, work) in conditions.items():
        before_context, before_work = context.states.clone(), work.clone()
        predictions = context.repeat_interleave(count).rollout(row["candidates"], host.predict)
        scores = model.cost(predictions, row["goal"].expand(count, -1), work.expand(count, -1))
        if not torch.equal(before_context, context.states) or not torch.equal(before_work, work):
            raise AssertionError("A private candidate changed its public context or work")
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite candidate score")
        pos, neg = scores[labels], scores[~labels]
        index = int(scores.argmin())
        output[name] = {
            "selected": index, "selected_success": bool(labels[index]),
            "pairs": int(pos.numel() * neg.numel()) if valid else 0,
            "correct_pairs": int((pos[:, None] < neg[None, :]).sum()) if valid else 0,
            "scores": scores.cpu().tolist(),
        }
    return {
        "episode": row["episode"], "interval": row["interval"], "valid": valid,
        "prefix_hit": row["prefix_hit"], "successful_candidates": int(labels.sum()),
        "last_receipt": diagnostics, "conditions": output,
    }


def main():
    from gile_lewm import make_host
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.75)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    old_dir = WORK / "activity_jepa_geometry_pusht_20261206"
    sys.path.insert(0, str(old_dir))
    spec = importlib.util.spec_from_file_location("historical_fixed_root_data", old_dir / "train_geometry.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    host = make_host("pusht", "cuda").eval().requires_grad_(False)
    model = RecurrentGeometry().to("cuda")
    saved = torch.load(HERE / "RECURRENT_FINAL.pt", map_location="cuda", weights_only=False)
    model.load_state_dict(saved["state"], strict=True)
    model.eval().requires_grad_(False)
    rows = [measure(model, host, row) for row in old.rows(host, "cuda")]
    expected = {"full", "receive_zero_propagated", "receive_zero_hold_full_post_work", "planning_read_zero"}
    if len(rows) != 24 or any(set(row["conditions"]) != expected for row in rows):
        raise ValueError("Expected 24 old development roots and all four fixed interventions")
    summaries = []
    for name in sorted(expected):
        valid_rows = [row for row in rows if row["valid"]]
        summaries.append({
            "condition": name, "valid_roots": len(valid_rows),
            "missed_success": sum(not row["conditions"][name]["selected_success"] for row in valid_rows),
            "correct_pairs": sum(row["conditions"][name]["correct_pairs"] for row in valid_rows),
            "pairs": sum(row["conditions"][name]["pairs"] for row in valid_rows),
            "changed_top_vs_full": sum(row["conditions"][name]["selected"] != row["conditions"]["full"]["selected"] for row in valid_rows),
        })
    output = HERE / "RECURRENT_FIXED_ROOT.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.write_text(json.dumps({"status": "COMPLETED", "summaries": summaries, "rows": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
```

### summarize_recurrent_fixed_root.py

```python
"""Group same-weight causal interventions by actual prefix length."""
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "RECURRENT_FIXED_ROOT.json").read_text(encoding="utf-8"))
summary = []
for h in (5, 15, 25):
    roots = [row for row in data["rows"] if row["interval"] == h]
    valid = [row for row in roots if row["valid"]]
    if len(roots) != 8:
        raise ValueError("Expected 8 real roots at each interval")
    for condition in ("full", "receive_zero_propagated", "receive_zero_hold_full_post_work", "planning_read_zero"):
        differences = []
        for row in valid:
            actual = row["conditions"]["full"]["scores"]
            altered = row["conditions"][condition]["scores"]
            differences.append(math.sqrt(mean((a - b) ** 2 for a, b in zip(actual, altered))))
        summary.append({
            "interval": h, "condition": condition,
            "all_roots": len(roots), "valid_mixed_roots": len(valid),
            "roots_with_nonzero_incoming_work": sum(row["last_receipt"]["incoming_u_rms"] > 0 for row in roots),
            "valid_roots_with_nonzero_incoming_work": sum(row["last_receipt"]["incoming_u_rms"] > 0 for row in valid),
            "incoming_work_rms_mean_all": mean(row["last_receipt"]["incoming_u_rms"] for row in roots),
            "receipt_field_difference_rms_mean_all": mean(row["last_receipt"]["basis_difference_rms"] for row in roots),
            "receipt_state_difference_rms_mean_all": mean(row["last_receipt"]["receipt_difference_rms"] for row in roots),
            "score_difference_rms_mean_valid": mean(differences) if differences else None,
            "changed_top": sum(row["conditions"][condition]["selected"] != row["conditions"]["full"]["selected"] for row in valid),
            "missed_success": sum(not row["conditions"][condition]["selected_success"] for row in valid),
            "correct_pairs": sum(row["conditions"][condition]["correct_pairs"] for row in valid),
            "pairs": sum(row["conditions"][condition]["pairs"] for row in valid),
        })
output = HERE / "RECURRENT_FIXED_ROOT_BY_H.json"
if output.exists():
    raise FileExistsError(output)
output.write_text(json.dumps({"status": "COMPLETED", "summary": summary}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(json.dumps(summary), flush=True)
```

### evaluate_recurrent_closed.py

```python
"""Execute the trained recurrent field on the unchanged eight-task PushT panel."""
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from recurrent_geometry import RecurrentGeometry

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
from lewm_context import LatentContext


def plan(host, model, context, goal, work, generator, warm):
    mean = goal.new_zeros((5, host.action_dim))
    if warm is not None:
        mean[:len(warm)] = warm
    scale = torch.ones_like(mean)
    actions, costs = [], []
    initial_states, initial_work = context.states.clone(), work.clone()
    for _ in range(15):
        noise = torch.randn((128, 5, host.action_dim), generator=generator, dtype=goal.dtype)
        candidates = noise.to(goal.device) * scale + mean
        candidates[0] = mean
        predictions = context.repeat_interleave(128).rollout(candidates, host.predict)
        scores = model.cost(predictions, goal.expand(128, -1), work.expand(128, -1))
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite CEM score")
        elite = candidates[torch.topk(scores, 13, largest=False).indices]
        actions.append(candidates.cpu().numpy())
        costs.append(scores.cpu().numpy())
        mean, scale = elite.mean(0), elite.std(0, correction=0)
    if not torch.equal(context.states, initial_states) or not torch.equal(work, initial_work):
        raise AssertionError("Candidate simulation changed public state")
    return mean, np.stack(actions), np.stack(costs)


@torch.no_grad()
def run(PushT, previous, host, model, task, interval, output):
    folder = output / f"r{interval:02d}_episode{task['episode']:02d}"
    folder.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    env, image = previous.previous.reset_task(PushT, task)
    goal = host.encode_rgb(task["rgb"][-1:])
    goal_state = task["state"][25]
    observed = host.encode_rgb(image[None])
    context = LatentContext.start(observed, host.history_length)
    work = torch.zeros_like(observed)
    Image.fromarray(image).save(folder / "raw_000.png")
    states, commands, successes = [env._get_obs().copy()], [], []
    first, warm, replans = None, None, 0
    start = time.perf_counter()
    try:
        with (folder / "BLOCKS.jsonl").open("x", encoding="utf-8") as log:
            while len(commands) < 50:
                selected, candidates, scores = plan(host, model, context, goal, work, generator, warm)
                np.savez_compressed(folder / f"search_{replans:02d}.npz", normalized_actions=candidates,
                                    costs=scores, selected=selected.cpu().numpy())
                replans += 1
                count = min(interval // 5, (50 - len(commands)) // 5)
                for index in range(count):
                    action = selected[index:index + 1]
                    prior = context.prior(action, host.predict)
                    for command in host.unpack_actions(action)[0].cpu().numpy():
                        _, _, terminated, truncated, _ = env.step(command)
                        state = env._get_obs().copy()
                        result = previous.previous.success_record(env, goal_state, state)
                        if bool(terminated) != result["success"] or truncated:
                            raise AssertionError("Native success predicate mismatch")
                        states.append(state)
                        commands.append(command.copy())
                        successes.append(result["success"])
                        if result["success"] and first is None:
                            first = len(commands)
                    image = previous.read_rgb(env)
                    observed = host.encode_rgb(image[None])
                    incoming_work = work
                    basis = model.basis(prior, goal, incoming_work)
                    singular = torch.linalg.svdvals(basis)
                    committed, work, filtered = model.receive(prior, observed, goal, incoming_work)
                    zero_committed, _, _ = model.receive(prior, observed, goal, torch.zeros_like(incoming_work))
                    context = context.commit(action, committed)
                    if not torch.isfinite(context.states).all() or not torch.isfinite(work).all():
                        raise FloatingPointError("Nonfinite committed state or work")
                    item = {
                        "raw_step": len(commands), "executed_normalized": action.cpu().tolist(),
                        "innovation_rms": float((observed - prior).square().mean().sqrt()),
                        "accepted_rms": float((committed - prior).square().mean().sqrt()),
                        "filtered_rms": float(filtered.square().mean().sqrt()),
                        "incoming_work_rms": float(incoming_work.square().mean().sqrt()),
                        "outgoing_work_rms": float(work.square().mean().sqrt()),
                        "receive_u_zero_difference_rms": float((committed - zero_committed).square().mean().sqrt()),
                        "singular_values": singular.flatten().cpu().tolist(),
                        "gain": (singular.square() / (1 + singular.square())).flatten().cpu().tolist(),
                        **result,
                    }
                    log.write(json.dumps(item, allow_nan=False) + "\n")
                    log.flush()
                    Image.fromarray(image).save(folder / f"raw_{len(commands):03d}.png")
                warm = selected[count:].detach()
        np.savez_compressed(folder / "ACTUAL_TRACE.npz", states=np.asarray(states),
                            relative_commands=np.asarray(commands), raw_success=np.asarray(successes))
        summary = {
            "episode": int(task["episode"]), "interval": interval, "first_success": first,
            "final_success": bool(successes[-1]),
            "continuous": first is not None and all(successes[first - 1:]),
            "replans": replans, "raw_steps": len(commands), "seconds": time.perf_counter() - start,
        }
        (folder / "RESULT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        env.close()


def main():
    from gile_lewm import make_host
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.75)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    old = WORK / "activity_jepa_work_rollout_pusht_20261205" / "pusht_mini"
    sys.path.insert(0, str(old))
    spec = importlib.util.spec_from_file_location("previous_development_evaluation", old / "run_evaluation.py")
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    PushT = previous.previous.load_environment_class()
    tasks = previous.previous.tasks_from_file()
    if len(tasks) != 8:
        raise ValueError("Expected exactly the eight predeclared development tasks")
    host = make_host("pusht", "cuda").eval().requires_grad_(False)
    model = RecurrentGeometry().to("cuda")
    saved = torch.load(HERE / "RECURRENT_FINAL.pt", map_location="cuda", weights_only=False)
    model.load_state_dict(saved["state"], strict=True)
    model.eval().requires_grad_(False)
    output = HERE / "recurrent_evaluation"
    output.mkdir(exist_ok=False)
    results = []
    for interval in (5, 15, 25):
        for task in tasks:
            results.append(run(PushT, previous, host, model, task, interval, output))
    summary = []
    for interval in (5, 15, 25):
        rows = [item for item in results if item["interval"] == interval]
        summary.append({
            "interval": interval, "n": len(rows),
            "first": sum(item["first_success"] is not None for item in rows),
            "final": sum(item["final_success"] for item in rows),
            "continuous": sum(item["continuous"] for item in rows),
        })
    (output / "RESULT.json").write_text(json.dumps({"status": "COMPLETED", "summary": summary, "results": results}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
```

### audit_recurrent_closed.py

```python
"""Compare saved development trajectories without rerunning environments."""
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
NEW = HERE / "recurrent_evaluation"
BASE = HERE / "evaluation"
new = json.loads((NEW / "RESULT.json").read_text(encoding="utf-8"))
base = json.loads((BASE / "RESULT.json").read_text(encoding="utf-8"))
rows = []
for case in new["results"]:
    h, episode = case["interval"], case["episode"]
    folder = NEW / f"r{h:02d}_episode{episode:02d}"
    with np.load(folder / "ACTUAL_TRACE.npz") as trace:
        commands = trace["relative_commands"].copy()
    with np.load(folder / "search_00.npz") as search:
        first_candidates = search["normalized_actions"][0].copy()
    entries = [json.loads(line) for line in (folder / "BLOCKS.jsonl").read_text(encoding="utf-8").splitlines()]
    item = {
        "interval": h, "episode": episode, "first_success": case["first_success"],
        "final_success": case["final_success"], "continuous": case["continuous"],
        "first_success_within_first_plan": case["first_success"] is not None and case["first_success"] <= h,
        "incoming_work_rms_mean": mean(x["incoming_work_rms"] for x in entries),
        "receipt_u_zero_difference_rms_mean": mean(x["receive_u_zero_difference_rms"] for x in entries),
    }
    for arm in ("euclidean", "anchored_static"):
        baseline = next(x for x in base["results"] if x["interval"] == h and x["episode"] == episode and x["arm"] == arm)
        oldfolder = BASE / f"r{h:02d}_{arm}_episode{episode:02d}"
        with np.load(oldfolder / "ACTUAL_TRACE.npz") as trace:
            difference = np.max(np.abs(commands - trace["relative_commands"]), axis=1)
        with np.load(oldfolder / "search_00.npz") as search:
            same_candidates = np.array_equal(first_candidates, search["normalized_actions"][0])
        diverged = np.flatnonzero(difference > 1e-6)
        item[arm] = {
            "first_success": baseline["first_success"], "final_success": baseline["final_success"],
            "continuous": baseline["continuous"], "same_first_candidates": same_candidates,
            "first_raw_action_difference": int(diverged[0] + 1) if len(diverged) else None,
        }
    rows.append(item)
summary = []
for h in (5, 15, 25):
    group = [row for row in rows if row["interval"] == h]
    summary.append({
        "interval": h, "first": sum(row["first_success"] is not None for row in group),
        "within_first_plan": sum(row["first_success_within_first_plan"] for row in group),
        "final": sum(row["final_success"] for row in group),
        "continuous": sum(row["continuous"] for row in group),
        "incoming_work_rms_mean": mean(row["incoming_work_rms_mean"] for row in group),
        "receipt_u_zero_difference_rms_mean": mean(row["receipt_u_zero_difference_rms_mean"] for row in group),
        "same_first_candidates_euclidean": sum(row["euclidean"]["same_first_candidates"] for row in group),
        "same_first_candidates_static": sum(row["anchored_static"]["same_first_candidates"] for row in group),
        "first_action_differs_euclidean": sum(row["euclidean"]["first_raw_action_difference"] == 1 for row in group),
        "first_action_differs_static": sum(row["anchored_static"]["first_raw_action_difference"] == 1 for row in group),
    })
output = HERE / "RECURRENT_CLOSED_AUDIT.json"
if output.exists():
    raise FileExistsError(output)
output.write_text(json.dumps({"status": "COMPLETED", "summary": summary, "rows": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(json.dumps(summary), flush=True)
```

### test_recurrent_geometry.py

```python
import torch

from recurrent_geometry import RecurrentGeometry, basis_regularizers


def test_observation_anchored_solution_and_accepted_innovation():
    torch.manual_seed(2)
    model = RecurrentGeometry(dim=12, rank=3).double()
    prior, observed, goal, work = (torch.randn(2, 12, dtype=torch.float64) for _ in range(4))
    basis = model.basis(prior, goal, work)
    metric = basis @ basis.transpose(-1, -2)
    eye = torch.eye(12, dtype=prior.dtype)
    exact = torch.linalg.solve(eye + metric, (observed + (metric @ prior.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)).squeeze(-1)
    committed, new_work, filtered = model.receive(prior, observed, goal, work)
    torch.testing.assert_close(committed, exact)
    torch.testing.assert_close(filtered, observed - committed)
    torch.testing.assert_close(new_work, 0.8 * work + 0.2 * (committed - prior))


def test_observation_is_exact_on_low_rank_orthogonal_complement():
    torch.manual_seed(3)
    model = RecurrentGeometry(dim=12, rank=3).double()
    prior, goal, work = (torch.randn(2, 12, dtype=torch.float64) for _ in range(3))
    basis = model.basis(prior, goal, work)
    q = torch.linalg.qr(basis).Q
    error = torch.randn_like(prior)
    error -= (q @ (q.transpose(-1, -2) @ error.unsqueeze(-1))).squeeze(-1)
    observed = prior + error
    committed, new_work, filtered = model.receive(prior, observed, goal, work)
    torch.testing.assert_close(filtered, torch.zeros_like(filtered), atol=1e-12, rtol=0)
    torch.testing.assert_close(committed, observed, atol=1e-12, rtol=0)
    torch.testing.assert_close(new_work, 0.8 * work + 0.2 * error, atol=1e-12, rtol=0)


def test_zero_innovation_and_two_real_arrivals():
    torch.manual_seed(4)
    model = RecurrentGeometry(dim=12, rank=3)
    prior, goal = (torch.randn(2, 12) for _ in range(2))
    work = torch.zeros_like(prior)
    committed, new_work, filtered = model.receive(prior, prior, goal, work)
    assert torch.equal(committed, prior)
    assert torch.equal(new_work, work)
    assert torch.equal(filtered, work)
    first = prior + torch.randn_like(prior)
    committed1, work1, _ = model.receive(prior, first, goal, work)
    second_prior = committed1 + 0.1
    second = second_prior + torch.randn_like(prior)
    committed2, work2, _ = model.receive(second_prior, second, goal, work1)
    torch.testing.assert_close(work2, 0.8 * work1 + 0.2 * (committed2 - second_prior))


def test_zero_state_has_no_normalization_offset_and_gradients_are_finite():
    torch.manual_seed(5)
    model = RecurrentGeometry(dim=12, rank=3)
    state, goal = (torch.randn(2, 12) for _ in range(2))
    work = torch.zeros_like(state, requires_grad=True)
    independent = torch.cat((torch.nn.functional.layer_norm(state, (12,)),
                             torch.nn.functional.layer_norm(goal, (12,)),
                             torch.zeros_like(work)), dim=-1)
    expected = model.field(independent).unflatten(-1, (12, 3)) / 12**0.5
    actual = model.basis(state, goal, work)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert torch.isfinite(work.grad).all()
    assert work.grad.abs().sum() > 0


def test_goal_is_fixed_and_candidate_cost_reads_work_without_mutation():
    torch.manual_seed(6)
    model = RecurrentGeometry(dim=12, rank=3)
    goal, work = (torch.randn(2, 12) for _ in range(2))
    original_work = work.clone()
    torch.testing.assert_close(model.potential(goal, goal, work), torch.zeros(2))
    predictions = torch.randn(2, 5, 12)
    full = model.cost(predictions, goal, work)
    zero = model.cost(predictions, goal, torch.zeros_like(work))
    assert torch.equal(work, original_work)
    assert full.shape == zero.shape == (2,)
    torch.testing.assert_close(model.cost(predictions, goal, torch.zeros_like(work)), zero)
    assert torch.isfinite(full).all() and torch.isfinite(zero).all()
    assert not torch.allclose(full, zero)


def test_two_arrival_gradient_reaches_previous_work():
    torch.manual_seed(7)
    model = RecurrentGeometry(dim=12, rank=3)
    prior, goal = (torch.randn(2, 12) for _ in range(2))
    first = prior + torch.randn_like(prior)
    committed1, work1, _ = model.receive(prior, first, goal, torch.zeros_like(prior))
    work1.retain_grad()
    second_prior = committed1 + 0.1
    second = torch.randn_like(prior)
    committed2, work2, _ = model.receive(second_prior, second, goal, work1)
    loss = model.potential(committed2, goal, work2).mean()
    loss.backward()
    assert torch.isfinite(work1.grad).all()
    assert work1.grad.abs().sum() > 0


def test_direction_penalty_preserves_column_scale_and_zero_is_finite():
    basis = torch.eye(5, 3, dtype=torch.float64).unsqueeze(0).requires_grad_()
    scaled = basis * torch.tensor([1.0, 2.0, 3.0], dtype=basis.dtype)
    cosine, cap = basis_regularizers(scaled, frobenius_limit=10.0)
    torch.testing.assert_close(cosine, torch.tensor(0., dtype=basis.dtype))
    torch.testing.assert_close(cap, torch.tensor(0., dtype=basis.dtype))
    _, cap = basis_regularizers(scaled, frobenius_limit=1.0)
    assert cap > 0
    zero = torch.zeros(1, 5, 3, dtype=basis.dtype, requires_grad=True)
    cosine, cap = basis_regularizers(zero, frobenius_limit=1.0)
    (cosine + cap).backward()
    assert torch.isfinite(zero.grad).all()
    assert cosine == 0  # Zero columns evade this penalty; it is not a rank guarantee.
```

### test_train_recurrent.py

```python
import random

import torch

from recurrent_geometry import RecurrentGeometry
from train_recurrent import physics_loss, ranking_loss


class ToyHost:
    history_length = 3
    action_mean = torch.tensor(0.)

    @staticmethod
    def predict(states, actions):
        # A fixed differentiable native-host stand-in, not a trained task model.
        return states[:, -1] + 0.1 * actions[:, -1].sum(dim=-1, keepdim=True)


def root(observations=3, mixed=True, prefix_hit=False):
    torch.manual_seed(1)
    labels = torch.tensor([True, False] if mixed else [True, True])
    return {
        "obs": torch.randn(observations, 12),
        "actions": torch.randn(observations - 1, 10),
        "goal": torch.randn(1, 12),
        "candidates": torch.randn(2, 5, 10),
        "labels": labels,
        "prefix_hit": prefix_hit,
    }


def test_raw0_and_multistep_mixed_roots_have_differentiable_task_loss():
    torch.manual_seed(2)
    model = RecurrentGeometry(dim=12, rank=3)
    for observations in (1, 3):
        loss, eligible = ranking_loss(model, ToyHost(), root(observations))
        assert eligible and torch.isfinite(loss)
        gradient, = torch.autograd.grad(loss, next(model.parameters()))
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_nonmixed_or_already_successful_roots_remain_sampleable_without_fabricating_rank_labels():
    model = RecurrentGeometry(dim=12, rank=3)
    for sample in (root(mixed=False), root(prefix_hit=True)):
        loss, eligible = ranking_loss(model, ToyHost(), sample)
        assert not eligible and loss == 0
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_physics_loss_uses_multistep_work_graph_and_real_future_targets():
    torch.manual_seed(3)
    model = RecurrentGeometry(dim=12, rank=3)
    rows = [{"latents": torch.randn(9, 12), "actions": torch.randn(8, 10)} for _ in range(4)]
    mse, anchor, cosine, cap, work = physics_loss(model, ToyHost(), rows, random.Random(0))
    loss = mse + anchor + 0.01 * (cosine + cap)
    loss.backward()
    assert work.grad is not None and torch.isfinite(work.grad).all() and work.grad.abs().sum() > 0
```

### test_recurrent_interventions.py

```python
import torch

from evaluate_recurrent_fixed_root import interventions, measure
from recurrent_geometry import RecurrentGeometry
from test_train_recurrent import ToyHost


def root(arrivals):
    torch.manual_seed(11)
    return {
        "obs": torch.randn(arrivals + 1, 12),
        "actions": [torch.randn(1, 10) for _ in range(arrivals)],
        "goal": torch.randn(1, 12),
        "candidates": torch.randn(8, 5, 10),
        "labels": torch.tensor([True, False] * 4),
        "prefix_hit": False,
        "episode": 0,
        "interval": arrivals * 5,
    }


def test_first_real_arrival_has_zero_incoming_work():
    torch.manual_seed(12)
    model = RecurrentGeometry(dim=12, rank=3)
    conditions, diagnostics = interventions(model, ToyHost(), root(1))
    assert diagnostics["incoming_u_rms"] == 0
    assert diagnostics["basis_difference_rms"] == 0
    assert diagnostics["receipt_difference_rms"] == 0
    torch.testing.assert_close(conditions["full"][0].states, conditions["receive_zero_propagated"][0].states)
    torch.testing.assert_close(conditions["full"][1], conditions["receive_zero_propagated"][1])


def test_history_interventions_separate_receipt_and_planning_read():
    torch.manual_seed(12)
    model = RecurrentGeometry(dim=12, rank=3)
    sample = root(3)
    conditions, diagnostics = interventions(model, ToyHost(), sample)
    full_context, full_work = conditions["full"]
    receipt_context, receipt_work = conditions["receive_zero_propagated"]
    hybrid_context, hybrid_work = conditions["receive_zero_hold_full_post_work"]
    planning_context, planning_work = conditions["planning_read_zero"]
    assert diagnostics["incoming_u_rms"] > 0
    assert diagnostics["receipt_difference_rms"] > 0
    torch.testing.assert_close(receipt_context.states, hybrid_context.states)
    torch.testing.assert_close(full_work, hybrid_work)
    torch.testing.assert_close(full_context.states, planning_context.states)
    assert torch.equal(planning_work, torch.zeros_like(planning_work))
    assert not torch.equal(receipt_work, full_work)
    output = measure(model, ToyHost(), sample)
    assert output["valid"] and len(output["conditions"]) == 4
```
