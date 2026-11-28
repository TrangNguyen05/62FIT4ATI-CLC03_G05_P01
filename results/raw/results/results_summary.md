# Kết quả Midterm GVLiD (sinh tự động bởi make_report.py)

Môi trường: {"python": "3.13.16", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130", "timm": "1.0.30", "sklearn": "1.6.1", "cuda_available": true, "gpu": "Tesla T4", "cpu_count": 2, "seeds": [42, 43, 44], "checkpoints": {"simple_cnn": null, "resnet18": "resnet18.tv_in1k", "mobilenetv3_small": "mobilenetv3_small_100.lamb_in1k", "convnext_tiny": "convnext_tiny.fb_in1k"}, "checkpoint_source": "Hugging Face Hub qua timm (https://huggingface.co/timm)"}

## Kết quả chính (test, trung bình ± độ lệch chuẩn qua các seed)

| Mô hình                | Checkpoint                      |   Số seed | Accuracy      | Macro-F1      | Tham số (M)   | GFLOPs   | GMACs   | Độ trễ ms/ảnh (Tesla T4)   | Thời gian train (s)   | Epoch tốt nhất   |
|:-----------------------|:--------------------------------|----------:|:--------------|:--------------|:--------------|:---------|:--------|:---------------------------|:----------------------|:-----------------|
| Simple CNN             | train từ đầu                    |         3 | 0.979 ± 0.002 | 0.927 ± 0.005 | 0.98          | 1.71     | 0.85    | 1.28                       | 229.1                 | 23.000 ± 4.000   |
| MobileNetV3-Small      | mobilenetv3_small_100.lamb_in1k |         3 | 0.978 ± 0.005 | 0.925 ± 0.021 | 1.52          | 0.11     | 0.06    | 6.57                       | 124.0                 | 12.667 ± 5.033   |
| ResNet-18              | resnet18.tv_in1k                |         3 | 0.982 ± 0.005 | 0.945 ± 0.006 | 11.18         | 3.63     | 1.81    | 3.16                       | 82.6                  | 6.000 ± 3.464    |
| ConvNeXt-Tiny          | convnext_tiny.fb_in1k           |         3 | 0.989 ± 0.007 | 0.965 ± 0.018 | 27.82         | 8.91     | 4.45    | 7.22                       | 121.7                 | 5.000 ± 2.000    |
| Histogram màu + LogReg | không có (mốc tham chiếu)       |         1 | 0.932         | 0.782         | –             | –        | –       | –                          | –                     | –                |

## Theo từng lớp

| Mô hình           | Lớp         |   Precision |   Recall |    F1 |   F1 std |   Số ảnh test |
|:------------------|:------------|------------:|---------:|------:|---------:|--------------:|
| Simple CNN        | healthy     |       1     |    0.994 | 0.997 |    0.003 |           164 |
| Simple CNN        | black_rot   |       0.862 |    0.8   | 0.827 |    0.012 |            15 |
| Simple CNN        | esca        |       0.981 |    1     | 0.991 |    0     |           106 |
| Simple CNN        | leaf_blight |       0.896 |    0.894 | 0.894 |    0.009 |            22 |
| MobileNetV3-Small | healthy     |       0.996 |    0.998 | 0.997 |    0.003 |           164 |
| MobileNetV3-Small | black_rot   |       0.893 |    0.778 | 0.818 |    0.061 |            15 |
| MobileNetV3-Small | esca        |       0.987 |    0.987 | 0.987 |    0.006 |           106 |
| MobileNetV3-Small | leaf_blight |       0.875 |    0.924 | 0.897 |    0.031 |            22 |
| ResNet-18         | healthy     |       0.99  |    0.998 | 0.994 |    0.005 |           164 |
| ResNet-18         | black_rot   |       0.914 |    0.844 | 0.872 |    0.029 |            15 |
| ResNet-18         | esca        |       0.997 |    0.981 | 0.989 |    0.01  |           106 |
| ResNet-18         | leaf_blight |       0.904 |    0.955 | 0.927 |    0.009 |            22 |
| ConvNeXt-Tiny     | healthy     |       0.996 |    0.998 | 0.997 |    0.003 |           164 |
| ConvNeXt-Tiny     | black_rot   |       0.932 |    0.911 | 0.92  |    0.041 |            15 |
| ConvNeXt-Tiny     | esca        |       0.997 |    0.994 | 0.995 |    0.005 |           106 |
| ConvNeXt-Tiny     | leaf_blight |       0.942 |    0.955 | 0.948 |    0.025 |            22 |

## Các cặp nhầm lẫn

| Mô hình           | Lớp thật    | Dự đoán     | Số ảnh / seed (TB ± std)   |   % của lớp thật |   Số ảnh test của lớp |
|:------------------|:------------|:------------|:---------------------------|-----------------:|----------------------:|
| ConvNeXt-Tiny     | black_rot   | leaf_blight | 1.3 ± 1.2                  |              8.9 |                    15 |
| ConvNeXt-Tiny     | leaf_blight | black_rot   | 1.0 ± 0.0                  |              4.5 |                    22 |
| ConvNeXt-Tiny     | esca        | healthy     | 0.7 ± 1.2                  |              0.6 |                   106 |
| ConvNeXt-Tiny     | healthy     | esca        | 0.3 ± 0.6                  |              0.2 |                   164 |
| MobileNetV3-Small | black_rot   | leaf_blight | 3.0 ± 1.7                  |             20   |                    15 |
| MobileNetV3-Small | leaf_blight | esca        | 1.0 ± 0.0                  |              4.5 |                    22 |
| MobileNetV3-Small | esca        | healthy     | 0.7 ± 1.2                  |              0.6 |                   106 |
| MobileNetV3-Small | esca        | black_rot   | 0.7 ± 0.6                  |              0.6 |                   106 |
| MobileNetV3-Small | leaf_blight | black_rot   | 0.7 ± 1.2                  |              3   |                    22 |
| MobileNetV3-Small | healthy     | black_rot   | 0.3 ± 0.6                  |              0.2 |                   164 |
| MobileNetV3-Small | black_rot   | esca        | 0.3 ± 0.6                  |              2.2 |                    15 |
| ResNet-18         | black_rot   | leaf_blight | 2.3 ± 1.5                  |             15.6 |                    15 |
| ResNet-18         | esca        | healthy     | 1.7 ± 1.5                  |              1.6 |                   106 |
| ResNet-18         | leaf_blight | black_rot   | 0.7 ± 0.6                  |              3   |                    22 |
| ResNet-18         | healthy     | black_rot   | 0.3 ± 0.6                  |              0.2 |                   164 |
| ResNet-18         | esca        | black_rot   | 0.3 ± 0.6                  |              0.3 |                   106 |
| ResNet-18         | leaf_blight | esca        | 0.3 ± 0.6                  |              1.5 |                    22 |
| Simple CNN        | black_rot   | leaf_blight | 2.3 ± 1.2                  |             15.6 |                    15 |
| Simple CNN        | leaf_blight | black_rot   | 2.0 ± 1.0                  |              9.1 |                    22 |
| Simple CNN        | healthy     | esca        | 1.0 ± 1.0                  |              0.6 |                   164 |
| Simple CNN        | black_rot   | esca        | 0.7 ± 0.6                  |              4.4 |                    15 |
| Simple CNN        | leaf_blight | esca        | 0.3 ± 0.6                  |              1.5 |                    22 |

Mô hình tốt nhất theo macro-F1: ConvNeXt-Tiny. 6 ảnh test bị đoán sai ít nhất 1 seed, xem tables/error_audit.csv.
