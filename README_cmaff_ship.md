# RT-DETR-CMAFF-Ship

该版本通过新增文件实现，不覆盖现有 `RTDETRShip + PyramidFusionShip`。共享 ResNet18、双模态数据读取、HybridEncoder/AIFI 和 RT-DETR decoder 保持不变，仅将三个尺度的融合替换为三个互不共享参数的 CMAFF。

## 融合流程

对每一个尺度 `P3/P4/P5`，输入可见光特征 `F_R` 和红外特征 `F_T`，形状均为 `[B,C,H,W]`。

差异增强分支：

```text
F_D = F_R - F_T
M_DM = sigmoid(Conv(GAP(F_D)) + Conv(GMP(F_D)))
F_DM = F_R * (1 + M_DM) + F_T * (1 + M_DM)
```

共有选择分支：

```text
F_C = F_R + F_T
s = GAP(F_C)
[M_R, M_T] = Softmax(FC_R(s), FC_T(s))
F_CM = F_R * M_R + F_T * M_T
```

最终融合：

```text
F_FUSE = F_DM + F_CM
```

Softmax 在两模态维度上执行，因此同一通道的 `M_R + M_T = 1`。共有选择分支的两个 FC 网络共享第一层，并按论文设置将通道压缩为 `C/32`。

该实现采用论文表 3 中效果最好的“差异增强与共有选择并联后相加”，没有使用论文中表现较差的 `Concat + 1x1 Conv` 变体。因此 CMAFF 输出直接保持 `[128,256,512]` 三个通道维度并进入原 HybridEncoder/AIFI。

## Channel-wise Information Entropy 可靠性分支

信息熵分支与原 DEM/CSM 并行读取未经加权的原始可见光、红外特征。它按样本、按通道使用两模态共同的 min/max 范围和固定 `[0,1]` 区间的 hard histogram 计算归一化 Shannon entropy，再由两模态的相对熵差生成通道可靠性权重。熵权重只作用于 DEM/CSM 已处理完成的两路 refined feature：

```text
F_refine_R = F_R * (1 + M_DM + M_CM_R)
F_refine_T = F_T * (1 + M_DM + M_CM_T)
W_R = sigmoid((H_R - H_T) / temperature)
W_T = 1 - W_R
F_FUSE = 2 * (W_R * F_refine_R + W_T * F_refine_T)
```

当 `H_R == H_T` 时，`W_R == W_T == 0.5`，最终融合严格退化为两路 refined feature 相加。P3/P4/P5 分别计算自己的 `[B,C]` entropy 和 `[B,C,1,1]` 权重，不跨尺度、样本或通道共享统计量。

配置位于 `configs/rtdetr/include/rtdetr_r18vd_rgbir_cmaff_ship.yml`：

```yaml
PyramidFusionCMAFFShip:
  use_entropy_reliability: True
  entropy_num_bins: 32
  entropy_temperature: 0.25
  entropy_eps: 1.0e-8
  entropy_debug: False
```

`use_entropy_reliability: False` 会执行原始 `DEM + CSM + Add` 路径。`entropy_debug: True` 不改变模型输出；三个尺度的权重和熵保存在 `model.fusion.last_entropy_debug`。hard histogram 是无参数、不可微的可靠性估计器，在 `torch.no_grad()` 和 float32 下计算；最终加权没有 detach refined feature，检测梯度仍会正常回传到主干、DEM 和 CSM。

## 固定模态缺失的多 seed 汇总评估

下面的命令顺序测试可见光缺失和红外缺失的 25%/50%/75%，每种条件使用默认的 5 个 seed（2026-2030），共执行 30 次评估：

```bash
python tools/eval_fixed_modality_seeds_ship.py \
  -c configs/rtdetr/rtdetr_r18vd_rgbir_cmaff_ship.yml \
  -r output/rtdetr_r18vd_rgbir_cmaff_ship/checkpoint.pth \
  --nproc-per-node 1
```

每次评估的完整日志、逐次 COCO 指标以及按条件计算的均值和样本标准差会统一写入 `evaluation_results/fixed_modalities_<时间戳>/`。其中 `runs.csv/json` 保存每个 seed 的结果，`summary.csv/json/txt` 保存 `mean ± sample std (N-1)`。使用多卡完成每一次评估时，将 `--nproc-per-node` 改为对应 GPU 数量并保持各次运行的 GPU 数量不变。

如果长任务中断，可以指定固定结果目录并续跑：

```bash
python tools/eval_fixed_modality_seeds_ship.py \
  -c configs/rtdetr/rtdetr_r18vd_rgbir_cmaff_ship.yml \
  -r output/rtdetr_r18vd_rgbir_cmaff_ship/checkpoint.pth \
  --results-dir evaluation_results/fixed_missing_exp01 \
  --resume-existing \
  --quiet
```

## 训练

```bash
python tools/train_cmaff_ship.py --amp
```

多卡训练：

```bash
torchrun --nproc_per_node=8 tools/train_cmaff_ship.py --amp
```

独立配置文件：

```text
configs/rtdetr/rtdetr_r18vd_rgbir_cmaff_ship.yml
configs/rtdetr/include/rtdetr_r18vd_rgbir_cmaff_ship.yml
```

旧通道注意力模型的 checkpoint 不能使用 `--resume` 严格恢复到 CMAFF 结构。如果希望复用旧模型中形状匹配的共享主干、编码器和解码器权重，应使用：

```bash
python tools/train_cmaff_ship.py \
  --tuning output/rtdetr_r18vd_rgbir_ship/checkpoint0295.pth \
  --amp
```

## 评估

```bash
python tools/train_cmaff_ship.py \
  -r output/rtdetr_r18vd_rgbir_cmaff_ship/checkpoint.pth \
  --test-only
```

模态缺失评估参数也可继续使用，例如令全部评估样本缺失红外：

```bash
python tools/train_cmaff_ship.py \
  -r output/rtdetr_r18vd_rgbir_cmaff_ship/checkpoint.pth \
  --test-only \
  --eval-missing-modality infrared \
  --eval-missing-ratio 1.0
```

## 参数量与 FLOPs

按正式训练输入 `640×640`、batch 1、300 queries 统计：

```bash
python tools/profile_cmaff_ship.py \
  --imgsz 640 \
  --batch 1 \
  --device cuda:0
```

脚本输出完整 `RT-DETR + CMAFF` 的 `Params (M)`、`FLOPs (G)`，并单独给出三个 CMAFF 的参数量。统计口径是一次乘法和一次加法合计为两个 FLOPs；如果其他工具输出的是 MACs，数值通常约为本脚本 FLOPs 的一半。
