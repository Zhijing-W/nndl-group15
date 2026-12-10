# Group 15 — Where to Say "Novel" in a Label Hierarchy

COMS 4776 课程项目。Zhijing Wu (zw3155)、Shun Yan (sy3208)。

每张 64×64 图预测两个标签：超类（bird / dog / reptile / novel）和子类（87 个已知子类 / novel）。
研究问题：在标签层级的**哪一层**说 "novel" 最划算 —— 平的两个头（M1）、超类→子类的树（M2）、
WordNet 中间分组（M3），加上 shuffled 对照（组大小不变、组员打乱）。

**跑出来的结果、图和结论都在 [EXPERIMENTS.md](EXPERIMENTS.md)。** 本文件只讲怎么把环境和数据跑起来。

## 环境

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python open_clip_torch torch torchvision pandas scikit-learn scipy
```

课程数据没有进仓库（`.gitignore` 排除了 `Released_Data_NNDL_2025/`），
从 Courseworks 下载解压到项目根目录即可，目录名保持 `Released_Data_NNDL_2025`。

## 复现阶段 1

```bash
D=Released_Data_NNDL_2025
.venv/bin/python phase1_starter.py extract  --data $D --train_dir $D/train_images --test_dir $D/test_images --out feats_c1
.venv/bin/python phase1_starter.py splits   --data $D --out splits.json
.venv/bin/python phase1_starter.py baseline --data $D --feats feats_c1 --splits splits.json --out runs/m1 --sweep --transductive
.venv/bin/python phase1_starter.py kshift   --data $D --feats feats_c1 --splits splits.json --out runs/m1
.venv/bin/python make_figs.py
```

Mac 上 `extract` 用默认 `--workers 0` 最稳；整轮（6288 train + 11180 test）CPU 上约 15 分钟。
`feats_c1/` 和 `splits.json` 已经在仓库里，前两步可以跳过，直接从 `baseline` 开始（约 1 分钟）。
`kshift` 约 3 分钟，它是第 4 节那个受控实验，和主流程独立。

`make_figs.py` 出 [EXPERIMENTS.md](EXPERIMENTS.md) 里那四张图，每张都有 PDF（矢量，给 NeurIPS 模板用）
和 PNG（给文档内联），放在 `figs/`。图里的标注一律英文，写报告时 `\includegraphics` 直接用。

## 共用接口

`feats_c1/` 和 `splits.json` 都已提交进仓库，直接 `git pull` 就能用，不需要重跑 extract。

| 文件 | 形状 / 说明 |
| --- | --- |
| `feats_c1/train_feats.npy` | (6288, 1, 512) float16，L2 归一化，行顺序同 `train_data.csv` |
| `feats_c1/test_feats.npy`  | (11180, 1, 512) float16，行顺序同 `test_names.txt` |
| `feats_c1/text_sub.npy`    | (87, 512) 子类文本原型 |
| `feats_c1/text_sup.npy`    | (3, 512) 超类文本原型 |
| `feats_c1/test_names.txt`  | 排好序的测试图文件名，一行一个 |
| `feats_c1/meta.json`       | arch / pretrained / crops / logit_scale |
| `splits.json`              | `train_data.csv` 的行号；每个 seed 有 `main`(train/val) 和 `loso`(每超类一组) |

模型输出统一为 `P_sup` (N, 4) 和 `P_sub` (N, 88)，列顺序同 mapping 文件（novel = 3 / 87）。
打分一律用 `phase1_starter.py` 里的 `report()` 和 `estimate_lb()`，保证可比。

## Novelty 规则与 severity

`baseline --rules` 选 novelty 规则，两个规则**在同一份数据、同一个按先验加权的目标上拟合**，
只有决策形式不同，所以差异可以归因到规则本身：

- `bias`（默认，proposal 公式 1）：给 novel 塞一个固定 logit `b`，和已知类一起过 softmax；拟合 (τ, b)。
- `msp`（对照，Hendrycks & Gimpel 2017）：只在已知类上算 softmax，取最大概率 m 当新颖度分数，
  再用 `sigmoid(a·m + c)` 映射成"属于已知类"的概率。拟合 (τ, a, c)。因为比赛算交叉熵，
  纯阈值版的 MSP 给不出概率，所以套了这层 logistic 映射。

输出文件名：`bias` 不加后缀（`test_pred_linear.csv`），其余加规则名（`test_pred_linear_msp.csv`）。

还有 **`--transductive`**：拟合完之后在无标签的测试图上平移一个标量，
让判出的新类率等于已知先验，额外写一份 `*_tr`。这修的是"规则在 K 个已知类上拟合、
在更多已知类上使用"造成的系统性偏差 —— 受控验证见 `kshift` 子命令。

`report()` 另外给出 mistake severity（Bertinetto et al. 2020）：

| 指标 | 含义 |
| --- | --- |
| `sub_acc_closed` | 闭集强制选择（丢掉 novel 列，必须从 87 个里选一个）的 top-1 准确率 |
| `sub_severity` | 答错时，预测与真值在标签树上最近公共祖先的高度；1 = 超类对了，2 = 超类也错 |
| `sub_sev_cross_super` | 错误中跨超类的比例 |
| `sub_false_novel` | 真值是已知类、却被判成 novel 的比例 |

实测结果和结论见 [EXPERIMENTS.md](EXPERIMENTS.md)。一句话：
**规则的函数形式几乎不影响排序，影响的是校准** —— 超类层两个规则的排序完全相同（Spearman = 1.0），
分歧只在子类层，而那里 `bias`（= energy score）更好。真正的杠杆是切点位置，不是用什么分数。

提交只有 5 次，所以模型选择由离线证据定：交 `linear` + `bias` + `_tr`（EXPERIMENTS.md §10）。

severity 刻意用**闭集**预测来算：novel 在树上没有位置，而且 `decode()` 会把子类锁进预测的超类里，
把 novel 混进来会让 severity 跟着拒识阈值跑，而不是反映错误落在哪。拒识那一面由 `sub_false_novel` 单独报。
所有模型用**同一棵评测树**，否则层数更深的模型会占便宜。`severity()` 预留了 `group` 参数，
M3 的 WordNet 分组做好后传进去，就从 1/2 两档变成 1（同组）/ 2（同超类）/ 3（跨超类）三档。

## 数据事实（已核对）

- 训练图 6288 张（`0.jpg`–`6287.jpg` 连续），测试图 **11180** 张（`0.jpg`–`11179.jpg` 连续）。
- `example_test_predictions.csv` 有 12377 行（`0.jpg`–`12376.jpg`），是**旧版本**的遗留文件，
  多出来的 1197 行在 `test_images/` 里没有对应图片。提交文件按 11180 行来写。
- 训练图和测试图统计上同分布：都是 64×64 RGB JPEG、无 EXIF、文件大小分布一致；
  目视抽样也是同一套生成风格（居中构图、浅景深）。**测试图同样是生成的，不是真实照片**，
  所以不存在 synthetic → real 的域偏移。测试集里能直接看到鱼等 novel 超类样本。
- 测试集新类比例由竞赛文档的 CLIP baseline 那一行反推：新超类 ≈ 0.28，新子类 ≈ 0.79。

## 分工

- Zhijing：特征与划分的基础设施、评分脚本、先验敏感度分析、Results / Analysis。
- Shun：M1 / M2 / M3 和 shuffled 对照的 PyTorch 实现。
