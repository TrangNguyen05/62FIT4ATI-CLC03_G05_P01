# Kết quả Midterm GVLiD (sinh tự động bởi make_report.py)

Môi trường: {"python": "3.13.16", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130", "timm": "1.0.30", "sklearn": "1.6.1", "cuda_available": true, "gpu": "Tesla T4", "cpu_count": 2, "seeds": [42, 43, 44], "checkpoints": {"simple_cnn": null, "resnet18": "resnet18.tv_in1k", "mobilenetv3_small": "mobilenetv3_small_100.lamb_in1k", "convnext_tiny": "convnext_tiny.fb_in1k"}, "checkpoint_source": "Hugging Face Hub qua timm (https://huggingface.co/timm)"}

## Kết quả chính (test, trung bình ± độ lệch chuẩn qua các seed)

| Mô hình                | Checkpoint                      |   Số seed | Accuracy      | Macro-F1      | Tham số (M)   | GFLOPs   | GMACs   | Độ trễ ms/ảnh (Tesla T4)   | Thời gian train (s)   | Epoch tốt nhất   |
|:-----------------------|:--------------------------------|----------:|:--------------|:--------------|:--------------|:---------|:--------|:---------------------------|:----------------------|:-----------------|
| Simple CNN             | train từ đầu                    |         3 | 0.966 ± 0.011 | 0.883 ± 0.029 | 0.98          | 1.71     | 0.85    | 1.81                       | 191.7                 | 18.000 ± 8.544   |
| MobileNetV3-Small      | mobilenetv3_small_100.lamb_in1k |         3 | 0.978 ± 0.005 | 0.925 ± 0.023 | 1.52          | 0.11     | 0.06    | 5.46                       | 139.6                 | 14.667 ± 3.215   |
| ResNet-18              | resnet18.tv_in1k                |         3 | 0.986 ± 0.011 | 0.949 ± 0.046 | 11.18         | 3.63     | 1.81    | 3.23                       | 81.7                  | 5.667 ± 3.215    |
| ConvNeXt-Tiny          | convnext_tiny.fb_in1k           |         3 | 0.997 ± 0.003 | 0.989 ± 0.009 | 27.82         | 8.91     | 4.45    | 6.24                       | 137.4                 | 6.333 ± 1.528    |
| Histogram màu + LogReg | không có (mốc tham chiếu)       |         1 | 0.922         | 0.791         | –             | –        | –       | –                          | –                     | –                |

## Theo từng lớp

| Mô hình           | Lớp         |   Precision |   Recall |    F1 |   F1 std |   Số ảnh test |
|:------------------|:------------|------------:|---------:|------:|---------:|--------------:|
| Simple CNN        | healthy     |       0.994 |    0.994 | 0.994 |    0.003 |           164 |
| Simple CNN        | black_rot   |       0.641 |    0.846 | 0.727 |    0.068 |            13 |
| Simple CNN        | esca        |       0.987 |    0.984 | 0.986 |    0.009 |           106 |
| Simple CNN        | leaf_blight |       0.912 |    0.754 | 0.825 |    0.04  |            23 |
| MobileNetV3-Small | healthy     |       0.998 |    0.992 | 0.995 |    0.002 |           164 |
| MobileNetV3-Small | black_rot   |       0.775 |    0.872 | 0.82  |    0.06  |            13 |
| MobileNetV3-Small | esca        |       0.985 |    0.997 | 0.991 |    0     |           106 |
| MobileNetV3-Small | leaf_blight |       0.936 |    0.855 | 0.894 |    0.036 |            23 |
| ResNet-18         | healthy     |       0.994 |    1     | 0.997 |    0.003 |           164 |
| ResNet-18         | black_rot   |       0.846 |    0.923 | 0.882 |    0.108 |            13 |
| ResNet-18         | esca        |       1     |    0.991 | 0.995 |    0.005 |           106 |
| ResNet-18         | leaf_blight |       0.952 |    0.899 | 0.924 |    0.076 |            23 |
| ConvNeXt-Tiny     | healthy     |       0.998 |    1     | 0.999 |    0.002 |           164 |
| ConvNeXt-Tiny     | black_rot   |       0.952 |    1     | 0.975 |    0.021 |            13 |
| ConvNeXt-Tiny     | esca        |       1     |    0.997 | 0.998 |    0.003 |           106 |
| ConvNeXt-Tiny     | leaf_blight |       1     |    0.971 | 0.985 |    0.013 |            23 |

## Các cặp nhầm lẫn

| Mô hình           | Lớp thật    | Dự đoán     | Số ảnh / seed (TB ± std)   |   % của lớp thật |   Số ảnh test của lớp |
|:------------------|:------------|:------------|:---------------------------|-----------------:|----------------------:|
| ConvNeXt-Tiny     | leaf_blight | black_rot   | 0.7 ± 0.6                  |              2.9 |                    23 |
| ConvNeXt-Tiny     | esca        | healthy     | 0.3 ± 0.6                  |              0.3 |                   106 |
| MobileNetV3-Small | leaf_blight | black_rot   | 3.3 ± 1.2                  |             14.5 |                    23 |
| MobileNetV3-Small | healthy     | esca        | 1.3 ± 0.6                  |              0.8 |                   164 |
| MobileNetV3-Small | black_rot   | leaf_blight | 1.3 ± 0.6                  |             10.3 |                    13 |
| MobileNetV3-Small | black_rot   | esca        | 0.3 ± 0.6                  |              2.6 |                    13 |
| MobileNetV3-Small | esca        | healthy     | 0.3 ± 0.6                  |              0.3 |                   106 |
| ResNet-18         | leaf_blight | black_rot   | 2.3 ± 2.3                  |             10.1 |                    23 |
| ResNet-18         | black_rot   | leaf_blight | 1.0 ± 1.0                  |              7.7 |                    13 |
| ResNet-18         | esca        | healthy     | 1.0 ± 1.0                  |              0.9 |                   106 |
| Simple CNN        | leaf_blight | black_rot   | 5.7 ± 1.2                  |             24.6 |                    23 |
| Simple CNN        | black_rot   | leaf_blight | 1.7 ± 0.6                  |             12.8 |                    13 |
| Simple CNN        | healthy     | esca        | 1.0 ± 1.0                  |              0.6 |                   164 |
| Simple CNN        | esca        | healthy     | 1.0 ± 0.0                  |              0.9 |                   106 |
| Simple CNN        | esca        | black_rot   | 0.7 ± 1.2                  |              0.6 |                   106 |
| Simple CNN        | black_rot   | esca        | 0.3 ± 0.6                  |              2.6 |                    13 |

Mô hình tốt nhất theo macro-F1: ConvNeXt-Tiny. 2 ảnh test bị đoán sai ít nhất 1 seed, xem tables/error_audit.csv.
