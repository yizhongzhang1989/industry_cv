# SfM 与 Gaussian Splatting

安装 `industry-cv[reconstruction]`，另外安装经过调用项目验证的 Brush 可执行文件。
库不下载程序、不安装驱动、不控制机器人。CPU SfM 通过 PyCOLMAP 4.2 执行；Brush
根据可用设备选择后端，AMD/Intel Vulkan 或 CPU 的实际设备以训练日志为准。

```python
from industry_cv import reconstruct_scene, export_gaussian_dataset, train_gaussian_splats

sfm = reconstruct_scene(
    "capture/images", "runs/new-sfm", masks="capture/masks",
    camera_mode="SINGLE", max_image_size=1600, threads=4,
)
if sfm["status"] != "reconstructed":
    raise RuntimeError(sfm)
export_gaussian_dataset(
    "runs/new-sfm/" + sfm["model"], "capture/images", "runs/new-dataset",
    masks="capture/masks", max_image_size=1024,
)
trained = train_gaussian_splats(
    "runs/new-dataset", "runs/new-training", executable="/path/to/brush_app",
    steps=3000, max_resolution=1024, eval_split_every=8,
)
print(trained["artifact"], trained["render_evaluations"])
```

`render_evaluations` 取自 Brush 日志；日志级别未输出评估时该数组可能为空。
可以直接比较保存的留出渲染，不依赖日志。清单必须来自事先声明的留出划分，不能只列
成功输出的图片，否则会隐藏缺失视角。沿用上例的 PNG/遮罩导出和相同分辨率：

```python
from industry_cv import evaluate_rendered_views

evaluation = evaluate_rendered_views(
    "runs/new-training/brush-input/images", "runs/new-training/exports/eval_3000",
    [r["renderer"] for r in trained["renderer_views"] if r["split"] == "evaluation"],
    masks="runs/new-training/brush-input/masks",
)
print(evaluation["status"], evaluation["aggregate"], evaluation["views"])
```

每个期望视角都保留，缺图、尺寸不一致、无有效区域或非法遮罩会使结果为 `incomplete`。
输入需为相同像素网格的 8 位 RGB，遮罩为同名 0/255 灰度图；不隐式缩放或按残差删点。
PSNR 汇总所有有效像素的均方误差，SSIM 仅使用完全位于有效区内的 11×11 高斯窗口。
精确相同图像的 `psnr_db` 为 null、`perfect_match` 为 true，便于保存为标准 JSON。
这与 Brush 自身的指标定义可能不同，只在相同输入、遮罩和定义下比较。接口不写文件，
调用方可将结果保存到自己的运行目录；它不证明留出划分独立、场景覆盖或几何精度。

上例的 3000 步用于初步预览，不是质量通过条件。可显式设置 `refine_every`，按数据集
视图数量和实际留出渲染调整加密频率；未设置时沿用 Brush 默认值。更频繁加密会增加
点数、内存和计算量，比较时应保存原模型、相同留出视图及训练参数。

`export_gaussian_viewer(model, new_directory, assets=..., eye=..., target=..., up=...)`
可以导出可交互的本地三维页面。`assets` 由调用方提供 Three.js 的 `three.module.js` 与
GaussianSplats3D 的 `gaussian-splats-3d.module.js`；库不下载或启动服务。相机参数使用
该重建的世界坐标。显式运行 `python -m http.server --bind 127.0.0.1 --directory VIEWER_DIR`
后打开页面，可旋转、缩放和恢复视角。页面只包含导出的模型及查看资源，不暴露采图配置。

所有输出目录必须是新目录，失败会留下明确状态，不能用上一次模型覆盖失败。

## 按相机位姿逐帧渲染

`export_gaussian_camera_renderer()` 用于调用方控制的视觉仿真实验，与交互预览独立：

```python
from industry_cv import export_gaussian_camera_renderer

page = export_gaussian_camera_renderer(
    "runs/training/exports/export_3000.ply", "runs/camera-renderer",
    assets="viewer-assets",
    camera_matrix=[[500, 0, 319.5], [0, 500, 239.5], [0, 0, 1]],
    camera_to_world=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    image_size=(640, 480),
)
```

上述相机仅示范参数格式，调用方必须提供模型坐标中的实际相机。内参使用 OpenCV
整数像素中心，图像已去畸变，不支持非零 skew；COLMAP 内参需先将主点减去 0.5。
`camera_to_world` 将相机 x 右、y 下、z 前映射到 PLY 世界坐标，必须是无缩放的右手
刚体变换；相似变换中的尺度应先用于相机中心换算，不能放入旋转矩阵。
平移、`near`（默认 0.001）、`far`（默认 1000）使用模型世界的长度单位，不隐含米制。
图像尺寸固定为 `(width, height)`，每维整数 1–4096，与浏览器窗口和设备像素比无关。

调用方显式启动本地 HTTP 服务及浏览器后，等待
`window.gaussianCameraRenderer.status` 变为 `ready` 或 `failed`；失败原因在 `error`。
模块加载失败也通过此状态报告。就绪时页面已渲染初始相机，之后顺序调用：

```javascript
const frame = await window.gaussianCameraRenderer.render({
  camera_matrix: nextIntrinsics,
  camera_to_world: nextCameraToWorld,
});
// frame: sequence, image_size, camera_matrix, camera_to_world, png_data_url
```

每次请求校验全部相机数据、强制完成深度排序后渲染，再同步读取 PNG data URL。
首次就绪还等待场景空间索引完成，避免初始和后续视角使用不同的节点选择。
返回 PNG 为不透明黑底，已合成 WebGL 透明度；可直接解码为 RGB。
初始图像序号为 1，后续成功请求递增；非法参数或并发请求拒绝且不改相机。
渲染执行失败会将状态置为 `failed`，该页面不再接受新帧。没有持续动画或自动重试；
调用方负责超时、浏览器/服务生命周期、帧保存，以及是否暂停自己的物理模拟。
Python 导出只写文件，不自带 Playwright 或服务器依赖；`camera.json` 的 `exported`
仅表示文件已导出，尚不证明浏览器能加载所提供的模块。

页面使用 Three.js 和 GaussianSplats3D 的 Viewer、完整排序及外部相机接口；调用方提供
兼容模块并保存版本，导出清单记录两个模块和 PLY 的 SHA256。球谐阶数可选 0、1、2，
默认 2；高阶训练模型在该查看器中截断，因此不能用此渲染替代原训练器的外观验收。
`antialiased=False` 默认关闭查看器额外抗锯齿，避免给标准 Gaussian 参数重复补偿；
如训练模型采用对应抗锯齿定义，应由调用方明确选择并验证。透明度剔除阈值固定为 1。
模型不包含的工具/机器人遮挡、碰撞体、摩擦或动力学不会由此接口补出；
米制尺度、标定、覆盖和机器人碰撞几何的验收标志始终为 false。

## 数据与验收边界

`SINGLE` 适用于一个固定焦点相机；多相机可按子目录组织并选择 `PER_FOLDER`，不要把
不同镜头或变焦前后的图片作为同一内参。原图需要重叠、纹理、清晰度及视差，纯平面、
重复孔阵列和反光可能产生错误配准，即使程序成功输出也需要检查。

可选遮罩与原图同尺寸，白色允许、黑色排除；`images/a.jpg` 对应 `masks/a.jpg.png`。
指定遮罩目录后，每幅图必须有遮罩。导出同时移除被排除的稀疏观测，变换图像与遮罩
到相同的无畸变坐标。JPEG 输入的遮罩导出会将对应 RGB 与模型路径一起改为 PNG，
避免 JPEG 压缩把遮挡区变为非零。

训练输出包含 `training.json`、完整日志、Gaussian PLY 和 Brush 留出渲染。进程退出零
且存在有效 Gaussian 属性及完整顶点数据时才记为 `trained`。超时/中断会结束本次拥有的
子进程并保留失败状态；不根据旧 PID 或日志自动恢复。默认从稀疏点开始训练。
可显式传入 `initial_gaussians="previous/exports/export_500.ply"`、非空 JSON 对象
`initialization_provenance={"source_run": "previous/training.json"}` 与 `start_step=500`，
以经过校验的旧 Gaussian 参数开始新训练。`steps=800` 表示执行索引 500–799 的
300 次更新；`start_step` 必须为 `[0, steps)` 内的整数，非零时必须提供初值。
这是带迭代索引偏移的新优化过程，不恢复优化器或随机状态，不保证与连续训练等价。
调用方负责核对旧模型的坐标、图像来源和留出划分；接口不会自动证明它们一致。
初值复制为本次 `brush-input/init.ply`，保存源路径、字节哈希、Gaussian 数量及来源声明，
不改动原模型。数据集根目录已有 `init.ply` 时仍拒绝，避免产生隐式或歧义的初值选择。

可选 `regularization` 对象只接受 `opac_loss_weight`、`scale_loss_weight`（有限数值
0–1）及 `aux_loss_time`（有限数值 0–2），布尔值和未知键拒绝；省略的键不向进程
传参，继续使用调用方 Brush 可执行文件的默认值。显式覆盖项保存在
`training.json.regularization`，失败记录也保留；不改写旧训练记录。

Brush 0.3.0 的默认辅助损失时段是 0.9，其实际系数为
`clamp(aux_loss_time - iter / total_steps, 0, 1)`。因此 `start_step / steps >= 0.9`
的后期训练默认不再施加尺度和透明度正则；调度不会因新建优化器而重新开始。
例如显式 `regularization={"aux_loss_time": 2.0}` 会让该版本在整个全局训练区间
保持系数 1；`1.0` 则在最终步附近衰减至零。调用方应事先声明选择并重新验证质量，
不能把开启正则化当作物理尺度或几何验收。公式及默认值依据
[上游固定版本](https://github.com/ArthurBrussee/brush/blob/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486/crates/brush-train/src/train.rs#L142)，
其他可执行文件版本的语义由调用方核对。

学习率衰减使用另一套状态。Brush 0.3.0 在进入 `start_iter` 循环前新建
`SplatTrainer`；其均值、尺度衰减器从初始学习率开始，每次实际更新推进一步，
不会先跳过 `start_step` 次。因此迭代索引偏移不等于学习率状态恢复。见固定版本的
[训练循环](https://github.com/ArthurBrussee/brush/blob/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486/crates/brush-process/src/train_stream.rs#L112)
及[衰减器初始化](https://github.com/ArthurBrussee/brush/blob/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486/crates/brush-train/src/train.rs#L78)。

可选 `learning_rates` 接受 `lr_mean`、`lr_mean_end`、`lr_coeffs_dc`、`lr_opac`、
`lr_scale`、`lr_scale_end`、`lr_rotation`，每项必须是 `(0, 1]` 内的有限数值，
布尔值、零和未知键拒绝。省略项保留可执行文件默认值；显式值传入对应 `--lr-*`
参数，并保存在 `training.json.learning_rates`，包括失败记录。调用方可以显式选择
较小的初始值以检验已有模型的后续优化，但这仍不恢复 Adam 动量、衰减器或随机状态。
学习率和质量门槛应在训练前固定；图像质量与物理几何验收仍需分别完成。

Brush 0.3.0 的图像尺寸探测会先精确读取 16387 字节；编码后更小的图像可能以
`early eof` 失败，即使它们是合法 PNG。该上游限制与正则参数无关，库保留实际退出
码及日志，不自动给图像补字节、增加噪声或更换验收图。微型合成接口测试应明确
记录其图像生成方式，实物重建仍使用真实采集输入。

训练前在输出目录的 `brush-input/` 复制一个只含当前模型的输入集，按原始名称排序，
改用唯一的平铺 `view000000.png` 等名称。Brush 0.3 的遮罩搜索及留出图保存不保留
多相机子目录，直接使用同名 `camera-a/frame.png`、`camera-b/frame.png` 会漏掉遮罩
或覆盖渲染文件。适配保留像素、相机、点和顺序，不改动原数据集；遮罩目录存在时
要求每个视图都有同尺寸的二值灰度遮罩。`training.json.renderer_views` 逐项记录
`source`、`renderer`、`render`、`split`（train/evaluation）和图片/遮罩 SHA256。
`render` 始终使用 PNG 扩展名；若原输入为无遮罩 JPEG，评估前须显式将参考图解码保存
为对应 `render` 名称的 PNG，不要将 JPEG 编码字节直接改名作为 PNG。
评估时以此映射选择 `brush-input/images` 与 `brush-input/masks` 中的原图和
`exports/eval_STEP` 中的对应渲染；若训练缩放了图像，先显式保存同网格的评估输入。

留出渲染验证训练外图像的颜色预测；SfM 使用了全部图像，因此这不是完全独立的几何
验证。库不自动接受模型覆盖、公制尺度或机器人碰撞精度，现场须另行评估。

## 已有相机/标志点观测作为初值

`export_known_scene(images, new_model_directory, views, landmarks, provenance=...,
max_error_px=2.0)` 可将外部提供的相机与标志点保存为 COLMAP 模型，再使用同一个
`export_gaussian_dataset()` 和训练入口。它不运行 SfM、不三角化，也不将输入标定自动验收。
适用于已经完成多相机标定的现场，或明确标为候选的重建初值试验。

每个 view 提供 `name`（图像目录内的相对路径）、`image_size`、`camera_model` 和
`camera_params`（COLMAP 定义）、`world_to_camera`（4×4 刚体矩阵），以及
`observations`（`landmark_id` 字符串和 `pixel` 二维像素列表）。`landmarks` 将同一
身份映射到三维位置，长度单位为 m。像素和相机参数使用 COLMAP 的像素中心约定；
OpenCV 整数中心输入需同时给像素和主点加 0.5，不能只变换其中之一。

输入至少含三幅不同图像，每视图至少四个唯一已知点，点必须位于图像和相机前方。
全部对应点须满足调用方事前给定的重投影上限，不按残差删点。共享至少两个视图的点
进入模型，其余身份写入排除清单。图像哈希、完整输入、来源和误差保存到
`known-scene.json`；拒绝重复图像、不安全路径、错误尺寸和无效几何，输出目录不能复用。

初始点颜色默认取全部观测图像的平均值。需要评价训练外颜色预测时，应显式传入
`color_view_names=[训练图像名称, ...]`，并与训练入口的留出划分一致；未选图像仍保留
几何对应，但不参与颜色初始化。清单必须非空、无重复且全部属于输入视图；共享点若
没有选中图像的颜色观测则拒绝，不从验证图回填。报告记录所选名称与逐点颜色观测数。
这只能隔离颜色初始化，不能使使用了留出图角点的位姿估计成为独立几何验证。

报告始终保留 `metric_scale_verified=false`、`camera_calibration_accepted=false` 和
`robot_collision_geometry_accepted=false`。使用已知板坐标初值不等于扫描得到离面深度，
视图渲染指标不证明输入标定正确；机器人仿真还需要独立的尺度、碰撞体和工具验收。


## 浮点 CPU 参考渲染

`GaussianCPURenderer` 缓存模型后可按显式相机顺序生成图像，不需要浏览器、GPU
或额外依赖。支持仅有 vertex 元素的 ASCII／小端 float32 Gaussian PLY，以及
完整的 SH0–SH3。字段按名字读取；`f_rest_*` 为标准的按颜色通道排列，尺度与
不透明度分别为 log scale／logit，四元数为 wxyz。非法数据、残缺系数和超出
`max_gaussians`（默认 500000）的模型拒绝，源模型不会被修改。

```python
import numpy as np
from industry_cv import GaussianCPURenderer

renderer = GaussianCPURenderer("runs/training/exports/export_3000.ply")
frame = renderer.render(
    camera_matrix=K, camera_to_world=camera_to_world, image_size=(640, 480),
    timeout_s=30,
)
rgb8 = np.rint(np.clip(frame["rgb"], 0, 1) * 255).astype(np.uint8)
```

相机约定与上面的浏览器接口一致：OpenCV 整数像素中心、相机 x 右／y 下／z 前，
无畸变、无 skew，刚体变换映射到 PLY 坐标。默认 `near=0.01`、`far=1e10` 使用
模型单位；调用方应按场景显式选择。球谐阶数默认使用模型完整阶数，也可显式
降低 `spherical_harmonics_degree`。图像大小每维为 1–4096 的整数。

返回 `rgb` 为 float32 RGB、已在黑底合成，值可能大于 1；`alpha` 为 float32
累积不透明度，不代表距离或置信度。颜色按模型数值计算，不自动转换 gamma。
负的球谐颜色在合成前取零，上界仅由调用方在最终显示时裁剪。与部分浏览器
查看器不同，不先把 DC 或各高斯颜色压缩为 8 位。投影协方差加 0.3 px²，按中心
深度稳定排序，alpha 范围 1/255–0.999；下一透射率不超过 1e−4 时跳过该贡献并
终止该像素。它是确定性的 CPU 参考实现，不保证与所有训练器逐像素一致。
算法约定参考 [Brush 0.3 固定源码](https://github.com/ArthurBrussee/brush/tree/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486/crates/brush-render/src/shaders)，
使用解析测试单独核对投影、遮挡顺序、高动态范围颜色及三阶方向响应。

`metadata` 保存模型哈希、相机、渲染约定及实际耗时。默认 30 秒有限时限在高斯
之间检查，不能中断单个 NumPy 操作；超时抛异常、不返回部分图像。调用不改变
全局线程设置或启动硬件。模型不包含的遮挡、碰撞、摩擦和接触物理不会被补出；
渲染一致性也不接受标定、尺度、覆盖或完整数字孪生。
