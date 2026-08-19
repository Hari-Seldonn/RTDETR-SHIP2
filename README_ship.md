# RT-DETR-Ship：可见光/红外双模态适配

## 网络数据流

```text
visible image  ─┐
                ├─ shared PResNet-18 ─┬─ visible P3/P4/P5 ─┐
infrared image ─┘                     └─ infrared P3/P4/P5 ─┤
                                                            ├─ Concat + Channel Attention + 1x1 Conv
                                                            └─ fused P3/P4/P5
                                                                     │
                                                          unchanged HybridEncoder/AIFI
                                                                     │
                                                          unchanged RT-DETR decoder
```

红外图像以单通道灰度模式读取，数据张量形状为 `[B, 1, H, W]`。进入共享 ResNet18 前，通过无参数的通道展开转换成 `[B, 3, H, W]`，不会引入独立红外 stem。`PResNetShip` 随后将两个模态沿 batch 维拼接并只执行一次 ResNet18，因此参数完全共享；再按 batch 拆回两套独立的 P3、P4、P5。`PyramidFusionShip` 在每个对应尺度上先拼接两种模态，再通过该尺度独立的通道注意力模块加权，最后用 1×1 卷积将通道压回 `[128, 256, 512]`。原来的 `HybridEncoder`、AIFI、FPN/PAN 和 decoder 没有改结构。

## 数据读取

数据描述文件是 `configs/dataset/ship_data_rgbir_ship.yaml`。当前已填入集群路径和以下配对规则：

```text
visible/images/train/vis_xxx.jpg
infrared/images/train/inf_xxx.jpg
visible/labels/train/vis_xxx.txt
```

标签直接读取 YOLO 检测格式 `class cx cy width height`，无需先转 COCO JSON。训练与验证评估所需的 COCO API 索引会在内存中构建。检测标注采用 visible 分支的标签；代码以可见光原始尺寸为基准，只要红外图的高度或宽度不同，就用 `cv2.resize(..., interpolation=cv2.INTER_LINEAR)` 将单通道红外图缩放到可见光画布。随后两幅图作为同一组数据进入变换流水线，共享随机裁剪、翻转以及最终训练尺寸缩放。红外分支不会执行 RGB 颜色扰动，缺失红外配对时会立即报错。

## 训练

代码同时兼容 torchvision 0.15 的 `datapoints` 接口和较新版本的 `tv_tensors` 接口；无需为了该接口名称手工修改数据集代码。船舶 ResNet18 配置也不会强制导入仅供 RegNet 使用的 `transformers` 包。

在 `rtdetr_pytorch` 目录运行：

```bash
python tools/train.py -c configs/rtdetr/rtdetr_r18vd_rgbir_ship.yml --amp
```

多卡训练示例：

```bash
torchrun --nproc_per_node=8 tools/train.py \
  -c configs/rtdetr/rtdetr_r18vd_rgbir_ship.yml --amp
```

如果数据实际位置改变，只需修改 `configs/dataset/ship_data_rgbir_ship.yaml`。批大小、工作进程数和增强配置位于 `configs/dataset/yolo_multimodal_ship.yml`。

## 成对推理

```bash
python tools/infer_ship.py \
  -r output/rtdetr_r18vd_rgbir_ship/checkpoint.pth \
  --visible /path/to/vis_xxx.jpg \
  --infrared /path/to/inf_xxx.jpg \
  --output results_ship.jpg
```

## 模态缺失评估

正常的双模态评估保持默认配置即可。仅在评估时随机令 30% 的样本缺失红外模态：

```bash
python tools/train.py \
  -c configs/rtdetr/rtdetr_r18vd_rgbir_ship.yml \
  -r output/rtdetr_r18vd_rgbir_ship/checkpoint0295.pth \
  --test-only \
  --eval-missing-modality infrared \
  --eval-missing-ratio 0.3
```

`--eval-missing-modality` 支持 `visible`、`infrared`、`random` 和 `none`。`random` 表示每个被选中的样本再随机缺失可见光或红外之一，不会同时缺失两种模态。比例采用逐样本独立随机抽样，因此实际比例会在设定值附近轻微波动；未设置 `--eval-missing-seed` 时，每次执行都会重新随机选择缺失样本。若需要复现实验，可显式增加 `--eval-missing-seed 123`。

也可以直接修改主配置中的 `eval_modal_dropout`。如果在训练配置里启用，该设置只影响每轮结束后的验证，不影响训练输入，但 `best_stat` 将对应模态缺失条件下的验证结果。
