# COMS 4776 课程项目（Group 15）：Where to Say "Novel" in a Label Hierarchy

成员：Zhijing Wu（zw3155）、Shun Yan（sy3208）。mentor 是 TA Vaishnavi。
**截止：12/14 下午 2 点**，Gradescope 交 4–6 页 NeurIPS 格式报告 + 可复现代码，报告里写清每人贡献。

## 任务
每张 64×64 图要预测两个标签：超类（bird / dog / reptile / novel）和子类（87 个已知子类 / novel）。
- 没见过的响尾蛇 → (reptile, novel)；猫 → (novel, novel)。
- 竞赛文档中的 CLIP ViT-B/32 baseline：超类 acc 80.42（seen 99.14 / novel 32.91），CE 1.36；子类 acc 13.10（seen 60.75 / novel 0.24），CE 4.44。
- 排行榜：每一层报准确率（overall / seen / unseen）和交叉熵。**交叉熵是所有测试图混在一起算的**，不分 seen / novel。排行榜还没开放。
- 评分看方法和分析，不看排名。

## 文件夹里的东西
- `train_images/`、`test_images/`：解压后的图片；`train_data.csv`（image, superclass_index, subclass_index, description）
- `superclass_mapping.csv`（novel = 3）、`subclass_mapping.csv`（novel = 87）
- `simple_cnn_demo.ipynb`、`example_test_predictions.csv`：官方 CNN demo（不是 CLIP），只用来参考提交格式
- `phase1_starter.py`：阶段 1 工具（extract / splits / baseline），详见文件开头的注释

## 已经定下的决定
- **冻结 CLIP ViT-B/32**，特征只算一次，缓存成文件。所有模型都读这份特征。
- **核心对比**：M1（平的两个头） vs M2（超类→子类的树） vs M3（WordNet 分组）+ shuffled 对照（组的大小不变，打乱组员）。同样的划分，同样的 novelty 规则。
- **测试集新类比例**（由 baseline 那一行反推）：新超类约 **0.28**，新子类约 **0.79**。拟合 novel 偏置 b 时，在图片层面按这个比例加权。
- **新超类**用 leave-one-superclass-out（LOSO）来拟合根节点。held-out 子类拟合不了根节点，因为它们的超类仍然已知。
- **固定的 held-out 子类**（每个超类 4 个）：reptile 35/57/15/63，dog 10/85/46/65，bird 4/41/59/28。
- 提交的概率**每一层分别校准**；联合 argmax（`decode()`）只用来出硬标签。
- 砍掉：LoRA（写成 future work）。multi-crop 只做一次快速检查（`--crops 5`）。

## 接口约定（和 Shun 共用）
- 特征：`feats_c1/`，内含 `train_feats.npy`（N,1,512，行顺序同 train_data.csv）、`test_feats.npy`、`text_sub.npy`、`text_sup.npy`、`meta.json`、`test_names.txt`
- 划分：`splits.json`（train_data.csv 的行号）。每个 seed 有 `main`（train/val）和 `loso`（每个超类一组 train/val）
- 模型输出：`P_sup`（N×4）、`P_sub`（N×88），列顺序同 mapping 文件。打分用 `phase1_starter.py` 里的 `report()` 和 `estimate_lb()`

## Zhijing 的任务
阶段 1（12/10 之前）
- [x] 装环境：`uv venv --python 3.11 .venv` + `uv pip install --python .venv/bin/python ...`
      （系统 python 是 3.14，torch 没有轮子，所以单独建了 venv）
- [x] extract / splits / baseline 都跑完了。数据在 `Released_Data_NNDL_2025/` 子目录里，
      所以实际命令是 `--data Released_Data_NNDL_2025 --train_dir Released_Data_NNDL_2025/train_images ...`，
      完整命令见 README。extract 在 Mac CPU 上约 15 分钟。
- [x] 数测试图数量：实际 **11,180** 张（`0.jpg`–`11179.jpg` 连续），proposal 是对的；
      `example_test_predictions.csv` 的 12,377 行是旧版本遗留，多出的 1,197 行没有对应图片。
      并排对比：**测试图也是生成的**，和训练图同一套风格（64×64、无 EXIF、文件大小分布一致），
      没有 synthetic → real 域偏移；测试集里肉眼就能看到鱼这类 novel 超类。
- [x] 建 GitHub 仓库：<https://github.com/Zhijing-W/nndl-group15>（私有）。
      `feats_c1/`（18 MB）和 `splits.json` **直接提交进了仓库**，不走 Drive，Shun `git pull` 即可。
      已邀请 Shun（`yanshun1111`，write 权限），等他接受邀请。
- [ ] 排行榜一开放，交 **`runs/m1/test_pred_linear_tr.csv`**（不是原版 —— `_tr` 是直推校准过的），
      概率在 `test_Psup_linear_tr.npy` / `test_Psub_linear_tr.npy`。（还没开放）
      **总共只有 5 次提交**，不能拿来试错。第 1 次的目的是从 overall/seen/unseen 三个数
      反推真实的新类比例 p = (overall − seen)/(unseen − seen)，把 0.28 / 0.79 这个
      全项目最大的假设变成已知量；2–4 留给 M2/M3，第 5 次应急。详见 EXPERIMENTS.md §10。

阶段 2（12/11–12/12）
- [x] MSP 对照（`--rules msp`）和 mistake severity 都加进 `phase1_starter.py` 了，
      补上 proposal 承诺但原计划漏掉的两项。用法见 README。
- [x] 直推式先验匹配（`--transductive`）+ 受控验证子命令（`kshift`）。
      一个标量平移，把 3.7% 的新超类率拉回 27.1%；受控实验里 CE 降 18–66%，
      没有 K 偏移时几乎不起作用。详见 EXPERIMENTS.md 第 4 节。
- [ ] 还欠 proposal 的：两阶段 logistic 校准器（`msp` 规则已经用了 logistic 映射，
      但 proposal 要的是在 max cosine 上估 a 和 b_s 的版本）、CLIP-Adapter。
      LoRA 已砍。时间不够就写进 limitations，别硬塞。
- [ ] 可选的正交轴：ViT-B/16 特征。理由不是"更大更好"，而是 64×64 放大 3.5 倍后
      B/32 只有 7×7 个 patch。**必须等 B/32 上的主表填满再做**，而且 M1/M2/M3
      要各自在同一份特征上比，否则混淆。handout 没有任何模型限制，查过了。
- [ ] 把 Shun 的 M1/M2/M3/shuffled 输出都用同一个计分器跑 3 个 seed，填进结果总表
- [ ] M3 的 WordNet 分组定好后，传给 `severity(..., group=...)`，severity 才有区分度
      （两层树上跨超类错误只有 0.5%，几乎没有头寸）
- [ ] 先验敏感度图：`prior_sweep_*.csv` → 横轴是拟合时用的先验，纵轴是 seen CE / novel CE / est CE
- [ ] 有时间再做：`--crops 5` 提特征，对比 M1

阶段 3（12/13–12/14 中午）：出图，主写 Results 和 Analysis。

## 注意
- 脚本里的 M1 是 sklearn 逻辑回归，只当参照；主表里的 M1 用 Shun 的 PyTorch 版本（文本向量初始化，公式 3），这样和 M2 公平比较。
- `est_*` 是把验证集的 seen / novel 部分按测试集比例重新加权得到的估计值，用来和 baseline 比。子类的 novel 部分只包含已知超类下的新子类。
- reptile 超类里其实也有两栖类（蛙、蝾螈）和三角龙。
- **规则选择已经定了，不用花提交次数**：超类层 bias 和 msp 的排序**完全相同**
  （Spearman = 1.0 —— 二分类 logit 对称，logsumexp 和 max-softmax 都是 |d| 的单调函数，
  数学必然）；子类层才分开，而那里 bias 赢（AUROC 0.891 vs 0.860）。
  **novelty 规则的函数形式几乎不影响排序，影响的是校准。**
- **别再试的死路**（已测过）：换 novelty 检测分数没用。`bias` 和 energy score（proposal ref [5]）
  的 Spearman = +1.000000，**它们是同一个排序**，我们等于早就实现了 [5]。
  kNN / 特征空间密度明显更差（0.755 vs 0.893）。排序质量已到顶，能捡的只有切点位置。
- **评分口径**（handout 第 3(3) 节 + 第 4 节，查过原文）：这类项目**明确不按性能评分**，
  看的是探索了哪些方法和分析质量。Quality 占 40%，拿满分需要"算法框 / 模型公式 /
  形式化的 conjecture"三者至少其一 —— 公式 1–3 已满足，**K 偏移那个发现正好能写成 conjecture**，
  两个都占上。Originality 25%、Clarity 30%、Significance 5%。
- **MSP 对照的关键发现**：验证集上 `bias` 明显赢（est_sup_ce 0.098 vs 0.369），
  但**真实测试集上反过来** —— `msp` 判了 25.7% 是 novel 超类（期望 28%，很准），
  `bias` 只判了 3.7%。说明 LOSO 拟合出来的绝对门槛 b 迁移不过去，
  而 MSP 这种相对量（最大 softmax 概率）对"已知超类从 2 个变 3 个"这个偏移更稳健。
  到底谁赢要等排行榜，但这个矛盾本身就是 Analysis 的好材料。
- **severity 的关键发现**：闭集强制选择下，跨超类的错误只占 0.5–0.7%
  （zero-shot 子类准确率才 70% 也一样）。CLIP 特征本身就几乎不越超类边界，
  所以两层树上 severity 没有改进空间，M2/M3 的收益只可能来自 novelty 决策。
  要让 severity 有区分度，必须上 M3 的 WordNet 分组（同组 / 同超类 / 跨超类三档）。
- **阶段 1 的关键发现**：linear probe 在测试集上只把 3.7% 判成 novel 超类（期望 ~28%），
  而 zero-shot 判了 19.6%。多出来的 novel 图主要被塞进了 reptile（linear 39.5% vs zero-shot 24.2%）——
  reptile 本来就是个杂烩桶，成了 open-set 的垃圾桶。LOSO 拟合出来的 b_sup 迁移到真实测试集时明显不够：
  LOSO 每折只剩 2 个已知超类，测试时有 3 个。这点要在 Analysis 里讲，也是 M2/M3 的动机。
- Mac 上跑 extract 时 `--workers 0`（默认值）最稳。
