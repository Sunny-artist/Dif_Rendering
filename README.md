# Dif_Rendering: 可微光栅化网格优化
## 徐子晴 202411081056 计算机科学与技术
本项目基于 **PyTorch3D** 框架，实现了一个完整的可微光栅化（Soft Rasterization）网格优化系统。通过多视角剪影图（Silhouette）监督信号，结合拉普拉斯平滑、边长一致性与法线一致性三种正则化损失，将一个初始的二十面球体逐步变形为目标奶牛网格的形状。整个优化过程利用软光栅化提供的非零梯度，有效避免了传统渲染中的梯度消失问题，并通过正则化防止网格自交、尖刺等局部最优陷阱。

## 目录

- [项目概述](#项目概述)
- [实验原理](#实验原理)
- [项目架构](#项目架构)
- [环境配置与依赖安装](#环境配置与依赖安装)
- [代码逻辑详解](#代码逻辑详解)
  - [1. 导入库与设备检查](#1-导入库与设备检查)
  - [2. 加载目标网格并归一化](#2-加载目标网格并归一化)
  - [3. 多视角相机与软光栅化渲染器](#3-多视角相机与软光栅化渲染器)
  - [4. 源网格初始化与优化器](#4-源网格初始化与优化器)
  - [5. 优化循环与损失计算](#5-优化循环与损失计算)
  - [6. 可视化与中间结果保存](#6-可视化与中间结果保存)
- [实现功能](#实现功能)
- [效果展示](#效果展示)

## 项目概述

**Soft-Rasterization-Opt** 是一个基于可微渲染的三维重建实验项目。其核心思想是从一个简单的球体网格出发，通过 20 个不同视角的剪影图监督信号，利用软光栅化提供的平滑梯度，逐步调整顶点坐标，最终“捏”出目标奶牛的形状。为了防止优化过程中出现网格自交、过度拉伸或表面粗糙，项目同时引入了三种正则化损失，确保生成结果的几何合理性与光滑性。

本项目的代码运行于**ModelScope** **Jupyter Notebook** 环境，利用 GPU 加速编译与渲染，完整实现从球体到奶牛的自动变形过程。

## 实验原理

将一个初始的“球体”通过梯度下降，逐渐“捏”成一头“奶牛”的形状，需要解决两个关键问题：

### 防梯度消失：软光栅化 (Soft Rasterization)

在传统渲染（硬光栅化）中，像素要么在三角形内，要么在三角形外。这种阶跃变化导致边界处的梯度为 0（即发生梯度消失），网络无法知道顶点该往哪个方向移动。为了解决这个问题，我们需要使用软光栅化。它通过计算像素到三角形边缘的距离，并利用 Sigmoid 函数在边界处产生平滑的概率过渡：

\[A(d) = \text{sigmoid} \left( \frac{d}{\sigma} \right)\]

其中 \(\sigma\) 控制边缘的模糊程度。这样，即使顶点在像素外部，也能提供微小但非零的梯度，引导顶点向正确方向移动。

### 防局部最优：网格正则化 (Mesh Regularization)

如果仅依靠图像差异（Loss）去移动顶点，顶点会为了迎合某个视角的投影而疯狂交叉、重叠，最终变成一团充满尖刺的“刺猬”，彻底陷入局部最优。为了保持网格的光滑和物理合理性，必须引入三种正则化损失：

- **拉普拉斯平滑 (Laplacian Smoothing)**：约束相邻顶点，防止表面出现尖锐突起。
- **边长一致性 (Edge Length Penalty)**：约束边长或过短的边，防止三角形严重拉伸。
- **法线一致性 (Normal Consistency)**：约束相邻三角形面的法线方向接近，保持表面平滑。

最终的总 Loss 为：

\[L_{\text{total}} = L_{\text{silhouette}} + w_{\text{lap}} L_{\text{lap}} + w_{\text{edge}} L_{\text{edge}} + w_{\text{normal}} L_{\text{normal}}\]

本项目代码中取 \(w_{\text{lap}}=1.0\)，\(w_{\text{edge}}=0.1\)，\(w_{\text{normal}}=0.01\)。

## 项目架构

由于本项目采用单文件 Notebook / Python 脚本实现，代码逻辑按顺序划分为以下功能模块：

```
Soft-Rasterization-Opt/
├── README.md                     # 项目说明文档
├── cow.obj                       # 目标奶牛网格模型（需与脚本同目录）
├── optimization.ipynb            # 主程序（或 .py 脚本）
└── output_meshes/                # 自动生成的中间模型保存目录
        ├── mesh_epoch_000.obj
        ├── mesh_epoch_020.obj
        └── ...
```

核心逻辑模块包括：依赖安装、数据加载、相机与渲染器配置、源网格初始化、优化循环、损失计算、可视化与保存。

## 环境配置与依赖安装

在运行代码前，需要执行以下安装步骤：

```python
# 1. 升级包管理工具
!pip install --upgrade pip

# 2. 安装前置依赖项与加速器（ninja 用于多核加速编译）
!pip install fvcore iopath matplotlib ninja

# 3. 使用 Gitee 链接直接源码编译安装 PyTorch3D
# ⚠️ 注意：加入 --no-build-isolation 可以防止某些云平台的严格沙箱隔离导致的编译报错
# 整个过程大约需要 5-10 分钟，请耐心等待！
!pip install "git+https://gitee.com/hongwenzhang/pytorch3d.git" --no-build-isolation
```

若在本地环境运行，建议使用 Conda 安装 PyTorch3D（参考官方文档）。确保已安装 PyTorch（GPU 版本更佳）。

## 代码逻辑详解

### 1. 导入库与设备检查

```python
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output 

import pytorch3d
from pytorch3d.io import load_obj, save_obj
from pytorch3d.structures import Meshes
from pytorch3d.utils import ico_sphere
from pytorch3d.loss import mesh_edge_loss, mesh_laplacian_smoothing, mesh_normal_consistency
from pytorch3d.renderer import (
    look_at_view_transform, FoVPerspectiveCameras,
    RasterizationSettings, MeshRasterizer, SoftSilhouetteShader, BlendParams
)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"当前运行设备: {device}")
print(f"PyTorch3D 版本: {pytorch3d.__version__}")
```

### 2. 加载目标网格并归一化

```python
obj_path = "cow.obj" 
if not os.path.exists(obj_path):
    raise FileNotFoundError("未找到 cow.obj，请确保代码文件与 obj 文件在同一目录下！")

verts, faces, _ = load_obj(obj_path)
faces_idx = faces.verts_idx.to(device)
verts = verts.to(device)
# 归一化：平移至原点，缩放到单位盒内
verts = (verts - verts.mean(0)) / max(verts.abs().max(0)[0]) 
cow_mesh = Meshes(verts=[verts], faces=[faces_idx])
```

### 3. 多视角相机与软光栅化渲染器

```python
num_views = 20
# 相机位置：半径 2.7，仰角 0°，方位角从 -180° 到 180° 均匀取 20 个
R, T = look_at_view_transform(2.7, torch.zeros(num_views), torch.linspace(-180, 180, num_views))
cameras = FoVPerspectiveCameras(device=device, R=R, T=T)

# 光栅化设置：图像 256x256，模糊半径对应 sigma=1e-4，每个像素最多收集 50 个面
raster_settings = RasterizationSettings(
    image_size=256,
    blur_radius=np.log(1./1e-4 - 1.)*1e-4,
    faces_per_pixel=50
)
rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
shader = SoftSilhouetteShader(blend_params=BlendParams(sigma=1e-4, gamma=1e-4))

# 预渲染目标网格的剪影图（作为优化目标）
target_silhouette = shader(rasterizer(cow_mesh.extend(num_views)), cow_mesh.extend(num_views))[..., 3]
```

### 4. 源网格初始化与优化器

```python
# 细分 4 次的二十面球体（约 2562 个顶点）
src_mesh = ico_sphere(4, device)
# 可优化的顶点偏移量
deform_verts = torch.zeros_like(src_mesh.verts_packed(), requires_grad=True)
optimizer = torch.optim.SGD([deform_verts], lr=1.0, momentum=0.9)

# 创建保存文件夹
output_dir = "output_meshes"
os.makedirs(output_dir, exist_ok=True)
print(f"中间模型将保存在目录: ./{output_dir}/")
```

### 5. 优化循环与损失计算

```python
epochs = 300
for i in range(epochs):
    optimizer.zero_grad()
    
    # 应用偏移量生成当前网格
    new_src_mesh = src_mesh.offset_verts(deform_verts)
    
    # 渲染当前剪影
    pred_silhouette = shader(rasterizer(new_src_mesh.extend(num_views)), new_src_mesh.extend(num_views))[..., 3]
    
    # 损失函数：剪影 MSE + 正则化
    loss_silhouette = ((pred_silhouette - target_silhouette) ** 2).mean()
    loss = loss_silhouette \
           + 1.0 * mesh_laplacian_smoothing(new_src_mesh) \
           + 0.1 * mesh_edge_loss(new_src_mesh) \
           + 0.01 * mesh_normal_consistency(new_src_mesh)
    
    loss.backward()
    optimizer.step()
    
    # 每 20 轮执行可视化和保存
    if i % 20 == 0 or i == epochs - 1:
        clear_output(wait=True)
        print(f"迭代步数: {i:03d}/{epochs} | 总 Loss: {loss.item():.4f} | 剪影误差: {loss_silhouette.item():.4f}")
        
        # 保存当前网格为 OBJ
        current_verts = new_src_mesh.verts_list()[0]
        current_faces = new_src_mesh.faces_list()[0]
        save_path = os.path.join(output_dir, f"mesh_epoch_{i:03d}.obj")
        save_obj(save_path, current_verts, current_faces)
        print(f"[*] 已保存当前 3D 模型至: {save_path}")
        
        # 显示剪影对比
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(target_silhouette[0].cpu().numpy(), cmap='gray')
        ax[0].set_title("Ground Truth Silhouette")
        ax[0].axis("off")
        ax[1].imshow(pred_silhouette[0].detach().cpu().numpy(), cmap='gray')
        ax[1].set_title(f"Optimizing... (Epoch {i})")
        ax[1].axis("off")
        plt.show()

print(f"优化完成！所有中间状态的 .obj 文件已保存在 {output_dir} 文件夹中。")
```

### 6. 可视化与中间结果保存

代码中每 20 轮迭代自动保存当前网格为 OBJ 文件，并刷新显示目标剪影与当前剪影的对比图。所有中间网格保存在 `output_meshes/` 目录下，便于后续查看变形过程。

## 实现功能

-  **可微软光栅化**：通过 Sigmoid 边界函数解决传统渲染的梯度消失问题，使顶点能够根据剪影误差沿梯度方向移动。
-  **多视角监督**：同时利用 20 个不同方位的剪影图，保证三维形状重建的完整性。
-  **三大正则化机制**：
  - 拉普拉斯平滑：避免局部尖刺与褶皱。
  - 边长一致性：防止三角形过度拉伸或收缩，维持网格均匀性。
  - 法线一致性：促使相邻面光滑过渡，提升表面质量。
-  **端到端梯度下降优化**：基于 PyTorch 自动微分，利用 GPU 加速渲染与损失计算。
-  **中间结果自动保存与可视化**：定期导出 OBJ 模型并显示剪影对比，便于调试与成果展示。

## 效果展示

经过 300 次迭代优化后，初始球体成功变形为与目标奶牛剪影高度匹配的网格。由于正则化项的共同作用，最终网格表面光滑、无自交或飞刺，验证了软光栅化与多约束联合优化的有效性。

> 以下为优化过程的典型演变（不同参数配置）：

### image_size=256、num_views=20、faces_per_pixel=50
> ![image_size=256、num_views=20、faces_per_pixel=50](渲染1.gif)



### image_size=384、num_views=30、faces_per_pixel=60
>> ![image_size=384、num_views=30、faces_per_pixel=60](渲染2.gif)


