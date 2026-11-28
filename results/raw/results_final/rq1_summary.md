# RQ1: IID và OOD theo vườn

| Mô hình           | F1_IID        | F1_OOD        | ΔF1 = IID − OOD   | Acc_IID       | Acc_OOD       |   Hạng IID |   Hạng OOD |
|:------------------|:--------------|:--------------|:------------------|:--------------|:--------------|-----------:|-----------:|
| Simple CNN        | 0.927 ± 0.005 | 0.883 ± 0.029 | 0.044 ± 0.025     | 0.979 ± 0.002 | 0.966 ± 0.011 |          3 |          4 |
| MobileNetV3-Small | 0.925 ± 0.021 | 0.925 ± 0.023 | 0.000 ± 0.044     | 0.978 ± 0.005 | 0.978 ± 0.005 |          4 |          3 |
| ResNet-18         | 0.945 ± 0.006 | 0.949 ± 0.046 | -0.004 ± 0.052    | 0.982 ± 0.005 | 0.986 ± 0.011 |          2 |          2 |
| ConvNeXt-Tiny     | 0.965 ± 0.018 | 0.989 ± 0.009 | -0.024 ± 0.009    | 0.989 ± 0.007 | 0.997 ± 0.003 |          1 |          1 |

Kendall τ giữa thứ hạng IID và OOD: 0.667 (p = 0.333, 4 mô hình)

## ΔF1 theo lớp

| model             | cls         |   F1_IID |   F1_OOD |    ΔF1 |
|:------------------|:------------|---------:|---------:|-------:|
| ConvNeXt-Tiny     | black_rot   |    0.92  |    0.975 | -0.055 |
| ConvNeXt-Tiny     | esca        |    0.995 |    0.998 | -0.003 |
| ConvNeXt-Tiny     | healthy     |    0.997 |    0.999 | -0.002 |
| ConvNeXt-Tiny     | leaf_blight |    0.948 |    0.985 | -0.037 |
| MobileNetV3-Small | black_rot   |    0.818 |    0.82  | -0.002 |
| MobileNetV3-Small | esca        |    0.987 |    0.991 | -0.003 |
| MobileNetV3-Small | healthy     |    0.997 |    0.995 |  0.002 |
| MobileNetV3-Small | leaf_blight |    0.897 |    0.894 |  0.004 |
| ResNet-18         | black_rot   |    0.872 |    0.882 | -0.01  |
| ResNet-18         | esca        |    0.989 |    0.995 | -0.006 |
| ResNet-18         | healthy     |    0.994 |    0.997 | -0.003 |
| ResNet-18         | leaf_blight |    0.927 |    0.924 |  0.003 |
| Simple CNN        | black_rot   |    0.827 |    0.727 |  0.1   |
| Simple CNN        | esca        |    0.991 |    0.986 |  0.005 |
| Simple CNN        | healthy     |    0.997 |    0.994 |  0.003 |
| Simple CNN        | leaf_blight |    0.894 |    0.825 |  0.069 |

Mô hình tốt nhất trên OOD: ConvNeXt-Tiny. 22 ảnh test OOD bị đoán sai ít nhất 1 lần; 22 ảnh đầu trong tables/ood_error_audit.csv dùng để kiểm tra thủ công.
