# Changelog

## Unreleased

- 新增 `inspect_region_change`：在调用方指定的固定图像区域中测量逐通道变化，
  返回变化像素比例、连通区域面积与原图坐标范围。保持原参考，不配准、不更新背景
  或归一化光照；不将图像稳定解释为无人、场景通行或物理安全。

- 新增 `CameraCalibration.propose_marker_region`：在输入图像中重新检测原生板角点，
  排除目标角点后，以其余全部点拟合并投影目标区域。显式指定角点数及残差限制，
  保留观测与残差，不将几何提案当作已解码身份、检测边界或标定验收。

- 新增 `inspect_marker_region_codes`，对可靠数据码元比较完整字典与四种旋转，
  输出未知码元、零矛盾候选数量、候选间距及对比度。严格结果原样保留，
  不补码、不纠错，也不把部分相容性当作完整检测、身份验收或运动授权。

- `decode_marker_region` 返回 `cell_evidence`，记录区域整流后的逐单元采样均值、
  二值采样、像素一致性、不确定单元及非黑边框位置；失败结果也保留证据。
  行列坐标从调用方提案的首角开始，既有对比度、一致性、黑边及零误码条件不变。

- 新增显式 `CameraCalibration.decode_marker_region`：在调用方提出的图像四边形内
  读取实际编码，要求黑边框、单元格对比度／像素一致性及字典零误码匹配；不接收
  预期 ID，不把区域提案当作已检测边界或标定角点，原检测入口不自动调用它。

- 新增 `CameraCalibration.observe_marker_identities`，独立返回解码成功且无歧义的
  网格标记身份和解码边界，排除重复及板外 ID。它不接受标定角点或授权运动；原有
  `observe` 和 `observe_marker_centers` 的亚像素细化与对称交点质量门槛保持不变。

- 新增 `GaussianCPURenderer`：显式相机的 NumPy SH0–SH3 浮点参考渲染，保留高斯
  高动态范围颜色至合成完成，避免浏览器的系数截断及提前 8 位裁剪。返回 RGB、alpha
  和来源／参数记录；有限超时、严格 PLY 校验，不启动硬件或自动接受物理孪生。

- `train_gaussian_splats` 增加显式、校验并记录的 `learning_rates` 参数；未指定时
  保留上游默认值。澄清 Brush 0.3 的步数偏移不会恢复学习率衰减器状态。

- `train_gaussian_splats` 增加显式、校验并记录的 `regularization` 覆盖项；未指定时
  不改变上游默认参数。说明后期调度偏移可能使默认辅助损失不再生效，保持新优化器
  与物理质量验收的区别。

- 新增 `export_gaussian_camera_renderer`：显式 OpenCV 内参和相机到世界刚体变换，
  导出可逐帧调用的 Gaussian 页面；每次等待完整排序，返回指定尺寸的 PNG。
  打包页面资源、记录模型/查看器哈希，默认关闭额外抗锯齿；不启动浏览器、服务或硬件。

- 更新标定工具子模块：启用对称交点的网格板使用轮廓拟合生成初始角点，再执行
  原有亚像素细化和对比度拒绝，避免初始点落在单条边上导致整块标记间歇丢失。
  普通网格板保留原初始算法，几何序号、配置序列化和质量门槛不变。

- `train_gaussian_splats` 增加显式 Gaussian 初值、来源记录和训练调度起点；验证并复制
  PLY，保留哈希和新优化器语义，拒绝无来源、非法起点及数据集中的歧义初值。

- 修复 Brush 最终 PLY 文件名的步数位宽：500 步导出为 `export_500.ply`，不固定补齐
  四位；仍仅检查本次请求的最终步数文件，不把较早检查点当作完整训练。

- `export_known_scene` 增加显式 `color_view_names`，可将初始点颜色限定在训练视图；
  保存逐点来源数量，无训练颜色的共享点拒绝，不从留出图回填。默认仍使用全部图像。

- Brush 训练前复制为唯一平铺视图/遮罩名称，保留原始视图、图像哈希及留出划分映射；
  修复多相机子目录中的遮罩未加载及同名留出图覆盖，不修改原数据集。

- 新增 `export_known_scene`：校验外部相机/标志点对应并导出可供 Gaussian 训练使用的
  COLMAP 初值，记录来源/误差/输入哈希；不将所提供几何冒充 SfM 或标定验收。

- 新增 `CameraCalibration.observe_marker_centers`：沿用原生网格角点身份，返回完整标记的
  板坐标中心及原图透视中心；排除部分/退化四边形，不授权机器人运动或声称物理接触。

- RTSP 默认使用单线程解码及 FFmpeg `nobuffer` / `low_delay`，避免多核机器的
  帧线程队列造成可见延时；新增 `CameraConfig.decoder_threads`（默认 1，1–64），
  打开流时核对实际线程数。ROS 同名参数需重启生效，原分辨率与接收时间语义不变。

- 新增可选 `industry_cv_ros` 包，提供 `camera_node_rtsp`、`camera_node_usb` 独立节点，
  共用采集生命周期、原图/压缩图发布、健康、快照与 Web 预览；核心导入仍不依赖 ROS。
  统一参数入口使用工具库 `robot_runtime_common`，Redis 参数保存显式启用。
  默认图像 QoS 为 best effort/depth 1，HTTP 默认关闭；旧服务名可显式 remap，
  RTSP 凭据改由环境提供。完整接口与参考实现差异见 `ros2/industry_cv_ros/README.md`。

- 新增 `evaluate_rendered_views`：显式视图清单、输入哈希、遮罩 PSNR/SSIM 与失败保留，
  不依赖训练日志的级别；颜色预测指标不自动接受几何或物理尺度。
- 新增通用板观测过滤、PnP 位姿、位姿散布、带显式限幅的刚体修正、局部图像平移、
  板平面/轴线交点和弹性接触模型。角点身份使用工具库完整序号，支持三类标定板。
  接触模型按访问等权，报告条件数和按访问分组的协方差；工具尺寸与运动限制由调用方提供。
- 新增 `USBCamera` / `USBCameraConfig`：显式打开 USB/V4L2 相机，采集进程隔离，
  主机接收时间与过期帧检查；默认不写入曝光或对焦设置。
- `CameraCalibration.observe` 为部分板观测保留完整角点序号；`run` 保存可重放的
  输入清单和原生 JSON 路径。`restore_calibration_report` 从保存状态直接生成原生报告，
  校验状态往返及原图身份，不重新拟合。
- 新增 `CameraCalibration` / `CalibrationView`：显式调用 camera_calibration_toolkit
  子模块完成内参、eye-in-hand、eye-to-hand 及原生报告，独立验证图不参与拟合。
- 新增工具库原生顺序角点导出及 `evaluate_corner_visits`；不包含机器人指令或现场参数。
- 标定依赖通过 `calibration` extra 安装；CI 初始化嵌套子模块并验证真实样例报告。
- 新增 `reconstruct_scene`、`export_gaussian_dataset` 和 `train_gaussian_splats`：CPU SfM、
  图像/遮罩一致去畸变及显式 Brush 训练。重建依赖通过 `reconstruction` extra 安装。
- 新增 `export_gaussian_viewer`，使用调用方提供的查看资源生成交互页面；不隐式启动网络服务。
- 训练可显式传入 `refine_every` 调整加密频率，未指定时沿用 Brush 默认值；
  标定工作流记录 Python、OpenCV、NumPy 和 SciPy 版本供跨环境重算对照。

## 0.2.0 — 首个功能版本，未发布

首次功能提交包含下列完整实现。0.1.0 仅指此前的本地开发阶段，尚未作为独立版本发布。

仓库从单一纽扣电池项目整理为可复用工具库，检测算法与 JSON 1.1 输出语义保持不变。

- 模块按 `core`、`acquisition`、`detectors`、`geometry`、`pipelines`、`cli` 分层；`Frame` 不再属于相机实现。
- 保留 `from industry_cv import ...` 顶层导入和 `industry-cv` 命令入口；`ButtonBatteryPipeline` 是领域明确的新名称，`VisionPipeline` 是兼容别名。
- 通用预设随 wheel 发布，通过 `load_profile()` 或 `industry-cv profiles` 使用。LR41 尺寸与上层抓取姿态拆分。
- 现场示例集中到 `examples/button_battery/`；知识记录归档到 `knowledge/cases/`；测试区分 unit、integration、regression。
- CI 增加在仓库外检查已安装 wheel，覆盖预设资源和真实图片 CLI。

### 0.1 → 0.2 迁移

| 旧位置/行为 | 新位置/行为 |
|---|---|
| `industry_cv.battery` | `industry_cv.detectors.button_battery`；优先使用顶层导出 |
| `industry_cv.camera` | `industry_cv.acquisition.rtsp`；`Frame` 从顶层或 `core.frame` 导入 |
| `industry_cv.calibration` | `industry_cv.geometry.planar` |
| `industry_cv.pipeline` | `industry_cv.pipelines.button_battery` |
| `industry_cv.cli.annotate` | `industry_cv.visualization.annotate` |
| `configs/button_battery.site.example.json` | `examples/button_battery/configs/vision.json` |
| `configs/lr41.defaults.json` | 名义物料数据在 `load_profile("parts/lr41")`，姿态在示例 `configs/integration.json` |
| `examples/site_integration.py`、`examples/evaluate.py` | `examples/button_battery/` 下同名文件 |
| `tests/fixtures/` | `tests/data/button_battery/` |
| `docs/knowledge/` | `knowledge/`，案例证据与图片在对应案例目录内 |

相机地址现在必须通过 `CameraConfig(host=...)` 或 `INDUSTRY_CV_CAMERA_HOST` 指定；用户名/密码默认空，路径默认 `/`，不再静默连接历史现场。已有本机 `.env` 已包含该相机全部参数，可继续使用。端口也支持环境变量 `INDUSTRY_CV_CAMERA_PORT`。

通用几何 API 的 `from_nominal_diameter` 要求调用方提供 `diameter_mm`；管线和几何的默认工作平面高度为 0 mm，不再默认某种电池厚度。LR41 可显式用包内预设传入 7.9 / 3.6 mm，或在 CLI 使用 `--part-profile parts/lr41`。`estimate-calibration` 需要 `--diameter-mm` 或 `--part-profile`。

现场集成示例仍默认 LR41：它读取物料预设与示例配置后显式传入尺寸，不需要手动标定即可运行估计模式。

## 0.1.0 — 未发布的开发阶段

初始实现：RTSP、纽扣电池检测与追踪、平面标定/尺寸估计、独立点验收、JSONL 接口、LR41 现场样例和技能。
