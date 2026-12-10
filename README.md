# Group 15 — Where to Say "Novel" in a Label Hierarchy

COMS 4776 课程项目。Zhijing Wu (zw3155)、Shun Yan (sy3208)。

每张 64×64 图预测两个标签：超类（bird / dog / reptile / novel）和子类（87 个已知子类 / novel）。
研究问题：在标签层级的**哪一层**说 "novel" 最划算 —— 平的两个头（M1）、超类→子类的树（M2）、
WordNet 中间分组（M3），加上 shuffled 对照（组大小不变、组员打乱）。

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
.venv/bin/python phase1_starter.py baseline --data $D --feats feats_c1 --splits splits.json --out runs/m1 --sweep
```

Mac 上 `extract` 用默认 `--workers 0` 最稳；整轮（6288 train + 11180 test）CPU 上约 15 分钟。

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
