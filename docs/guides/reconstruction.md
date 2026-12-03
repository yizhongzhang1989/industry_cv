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

上例的 3000 步用于初步预览，不是质量通过条件。可显式设置 `refine_every`，按数据集
视图数量和实际留出渲染调整加密频率；未设置时沿用 Brush 默认值。更频繁加密会增加
点数、内存和计算量，比较时应保存原模型、相同留出视图及训练参数。

`export_gaussian_viewer(model, new_directory, assets=..., eye=..., target=..., up=...)`
可以导出可交互的本地三维页面。`assets` 由调用方提供 Three.js 的 `three.module.js` 与
GaussianSplats3D 的 `gaussian-splats-3d.module.js`；库不下载或启动服务。相机参数使用
该重建的世界坐标。显式运行 `python -m http.server --bind 127.0.0.1 --directory VIEWER_DIR`
后打开页面，可旋转、缩放和恢复视角。页面只包含导出的模型及查看资源，不暴露采图配置。

所有输出目录必须是新目录，失败会留下明确状态，不能用上一次模型覆盖失败。
`SINGLE` 适用于一个固定焦点相机；多相机可按子目录组织并选择 `PER_FOLDER`，不要把
不同镜头或变焦前后的图片作为同一内参。原图需要重叠、纹理、清晰度及视差，纯平面、
重复孔阵列和反光可能产生错误配准，即使程序成功输出也需要检查。

可选遮罩与原图同尺寸，白色允许、黑色排除；`images/a.jpg` 对应 `masks/a.jpg.png`。
指定遮罩目录后，每幅图必须有遮罩。导出同时移除被排除的稀疏观测，变换图像与遮罩
到相同的无畸变坐标。JPEG 输入的遮罩导出会将对应 RGB 与模型路径一起改为 PNG，
避免 JPEG 压缩把遮挡区变为非零。

训练输出包含 `training.json`、完整日志、Gaussian PLY 和 Brush 留出渲染。进程退出零
且存在有效 Gaussian 属性及完整顶点数据时才记为 `trained`。超时/中断会结束本次拥有的
子进程并保留失败状态；不根据旧 PID 或日志自动恢复。当前接口从稀疏点开始训练，
显式拒绝可能被 Brush 隐式加载的 `init.ply`。

留出渲染验证训练外图像的颜色预测；SfM 使用了全部图像，因此这不是完全独立的几何
验证。库不自动接受模型覆盖、公制尺度或机器人碰撞精度，现场须另行评估。
