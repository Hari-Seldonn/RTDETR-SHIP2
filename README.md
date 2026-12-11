# 基于RT-DETR的双模态船舶检测模型
面向海面监测中光照变化、低对比度及单一模态信息不足等场景，构建 RGB–IR 双模态船舶检测模型。项目基于 RT-DETR，利用配对的可见光与红外图像完成目标定位和类别识别，覆盖客船、渔船、货船、浮标、拖船等 7 类目标

这是与原 `RTDETRCMAFFShip` 完全隔离的新实验变体。原 CMAFF、原通道级 entropy 模块、原训练入口和原配置文件均未修改。

### 性能数据
| 指标 | EI2DET | LASFNet | LCAFNet | MM-DETR | RT-DETR | Ours |
|---|---:|---:|---:|---:|---:|---:|
| FLOPs (G) | 220.500 | 26.622 | 46.969 | 122.250 | 95.738 | 95.670 |
| Params (M) | 128.619 | 7.982 | 15.415 | 50.004 | 20.952 | 30.156 |
| mAP@0.5:0.95 | 0.595 | 0.611 | 0.583 | 0.715 | 0.703 | **0.744**|
| mAP@0.5 | 0.720 | 0.767 | 0.748 | 0.850 | 0.810 | **0.850** |
| mAP@0.75 | 0.663 | 0.689 | 0.669 | 0.774 | 0.768 |**0.801** |
| Passenger | 0.641 | 0.708 | 0.629 | 0.830 | 0.821 | **0.851** |
| Fishing | 0.425 | 0.397 | 0.423 | 0.458 | 0.432 | **0.481** |
| Cargo | 0.677 | 0.734 | 0.673 | 0.811 | 0.818 | **0.838** |
| Buoy | 0.677 | 0.669 | 0.699 | 0.604 | 0.743 | **0.753** |
| Tug | 0.664 | 0.689 | 0.655 | 0.757 | 0.762 | **0.800** |
| haijing | 0.605 | 0.526 | 0.556 | 0.747 | 0.584 |**0.693** |
| SAR | 0.473 | 0.551 | 0.442 | 0.798 | 0.760 | **0.789** |

### 实验分析
| 模型配置 | 缺失模态 | 缺失样本率 1 | 0.75 | 0.5 | 0.25 | 0 |
|---|---|---:|---:|---:|---:|---:|
| RT-DETR | 红外 | 0.205 | 0.326 | 0.478 | 0.591 | 0.703 |
| RT-DETR | 可见光 | 0.324 | 0.420 | 0.525 | 0.616 | 0.703 |
| ours | 红外 | **0.578** | **0.623** | **0.676** | **0.710** | **0.743** |
| ours | 可见光 | **0.642** | **0.669** | **0.695** | **0.720** | **0.743** |

## 与原通道级 entropy 版本的差异

1. entropy 不在 P3/P4/P5 特征图上计算，而是在模型收到 RGB/IR 输入后、共享 ResNet18 和模型内 multi-scale resize 之前计算。
2. RGB 先按照 `Y=0.299R+0.587G+0.114B` 转换为单通道亮度，再与单通道 IR 比较。
3. 每个样本将亮度图和 IR 图的全部 `H*W` 数值分别展开，只产生 `H_R/H_T: [B]`。
4. 最终权重为 `W_R/W_T: [B,1,1,1]`。同一样本的所有通道以及 P3/P4/P5 三个尺度共享同一对输入图像可靠性权重。
5. 权重分别作用于进入CMAFF之前的P3/P4/P5原始双模态特征；DEM和CSM随后在加权特征上执行，其可学习层、注意力公式和三个融合位置不变。

当前融合顺序为：

```text
F_R_weighted = 2 * W_R * F_R
F_T_weighted = 2 * W_T * F_T
F_fuse = CMAFF(F_R_weighted, F_T_weighted)
       = DEM(F_R_weighted, F_T_weighted)
       + CSM(F_R_weighted, F_T_weighted)
```

不再对CMAFF处理完成后的refined feature进行熵权重加权。当`W_R=W_T=0.5`时，进入CMAFF的两路特征与原始特征严格相同。

## 模态独立熵基线校准

RGB亮度熵和IR熵分别相对正常训练集基线进行标准化：

```text
z_R = (H_R - median_R) / (IQR_R + eps)
z_T = (H_T - median_T) / (IQR_T + eps)
score_R = z_R
score_T = z_T
[W_R, W_T] = softmax([score_R, score_T] / temperature)
```

当前训练集统计量为：

```text
median_R = 0.4663880616, IQR_R = 0.2988914773
median_T = 0.7912458181, IQR_T = 0.5481389984
```

有符号标准化熵越高，模态权重越大；`temperature` 越小，权重差异越明显。当两种模态都位于各自训练集熵中位数时，`W_R=W_T=0.5`，融合严格退化为两路 refined feature 相加。模块没有全零硬门控；全零模态仍通过上述偏差与softmax产生软权重。

训练集统计脚本：

```bash
python tools/collect_global_input_entropy_stats_ship.py \
  -c configs/rtdetr/rtdetr_r18vd_rgbir_cmaff_global_input_entropy_ship.yml \
  --device cuda:0 \
  --passes 1
```

## 训练

训练阶段启用互斥模态缺失增强。每个 epoch 根据训练集 image ID 和固定种子
重新生成不重叠的样本集合：10% 样本将整幅可见光张量置零，10% 样本将整幅
红外张量置零，其余 80% 保持双模态完整。置零发生在数据增强之后、模型输入
熵计算之前，所以缺失模态的输入熵严格为 0。该策略不修改标签，不影响验证集，
也不改变 CMAFF；加权后的两路特征仍完整执行原始 `DEM + CSM`。
当前 5,940 个训练样本对应每轮 594 个可见光缺失、594 个红外缺失和
4,752 个完整双模态样本；各集合随 epoch 确定性重排，断点续训可以复现。

对应配置：

```yaml
train_modal_dropout:
  enabled: True
  visible_missing_ratio: 0.10
  infrared_missing_ratio: 0.10
  seed: 2026
```

```bash
python tools/train_cmaff_global_input_entropy_ship.py --amp
```

多卡：

```bash
torchrun --standalone --nproc_per_node=8 \
  tools/train_cmaff_global_input_entropy_ship.py --amp
```

## 评估

```bash
python tools/train_cmaff_global_input_entropy_ship.py \
  -r output/rtdetr_r18vd_rgbir_cmaff_global_input_entropy_ship/checkpoint.pth \
  --test-only
```

IR 全缺失：

```bash
python tools/train_cmaff_global_input_entropy_ship.py \
  -r output/rtdetr_r18vd_rgbir_cmaff_global_input_entropy_ship/checkpoint.pth \
  --test-only \
  --eval-missing-modality infrared \
  --eval-missing-ratio 1.0 \
  --eval-missing-seed 2026
```

设置 `entropy_debug: True` 后，当前 batch 的输入 entropy 和权重保存在：

```python
model.last_input_entropy_debug
```

## 固定模态缺失的多 seed 汇总

更新后的汇总脚本会读取 YAML 中的 `model`，为本变体自动选择 `tools/train_cmaff_global_input_entropy_ship.py`：

```bash
python tools/eval_fixed_modality_seeds_ship.py \
  -c configs/rtdetr/rtdetr_r18vd_rgbir_cmaff_global_input_entropy_ship.yml \
  -r output/rtdetr_r18vd_rgbir_cmaff_global_input_entropy_ship/checkpoint0299.pth \
  --nproc-per-node 8 \
  --results-dir evaluation_results/fixed_missing_global_input_entropy \
  --resume-existing \
  --quiet
```

如需手动指定入口，可以增加：

```bash
--entrypoint tools/train_cmaff_global_input_entropy_ship.py
```
