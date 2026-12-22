---
description: 视觉找物-接近技能。用户说“在某区域/附近找某物体”“找X”“找到X抓起来”时优先调用：到目标区域后原地 360° 相机找物，首次看到即用导航走到目标前方 0.25 m 停车趴下；不抓取，READY 后交给 depth_grasp.pick_pick。不要自己用相机快照+底盘转动人工找。
---

# object_seek.search_find

命名空间 `robonix/skill/search`，能力 `robonix/skill/search/find`，传输 MCP。pilot 能力目录里的名字是 `object_seek.search_find`。

## 什么时候调

- 用户说“去茶水间找红色胡萝卜玩具”“导航去茶水间，在附近找到胡萝卜，走过去抓起来，带到 test 区域放下”这类**找物 / 找物并抓取**任务：先用 navigation 把狗带到目标区域，到达后调用本技能；本技能负责“在附近找 → 走到抓取站位 → 趴下”，不负责抓取和搬运。
- 完整任务的编排示例（用户原话“导航去茶水间，在附近找到胡萝卜，走过去抓起来，带到 test 区域放下”）：
  1. `scene.scene_list_regions` / `scene.scene_goal_region` 解析区域目标位，`nav2.navigation_navigate` 导航到目标区域（如茶水间）。
  2. 到达后调用 `object_seek.search_find({"target": "red carrot toy", "timeout_s": 0})`；**不要**自己用 `realsense_camera.camera_snapshot` + `lynx_quadruped.chassis_move` 原地转/拍照人工找。
  3. 返回 READY（狗已停在目标正前方、前缘净距固定 0.25 m 并趴下）后直接调用 `depth_grasp.pick_pick(object_name="胡萝卜")`，不要先单独 observe。
  4. 要“带到 test 区域放下”时，抓取后再导航到 test 区域，调用 `depth_grasp.pick_put_down`。
- `scene.scene_find` 只查已登记物体；返回空只说明 scene 没登记，不代表附近没有，之后必须调用本技能用相机找。
- `object_seek` 平时在 provider_availability 里显示 `inactive` 是懒激活，第一次调用会自动激活，可以直接调用。
- 每次请求必须给且仅给一个品类；`target` 必须是部署 `detector.targets` 词表里的一个英文提示词：本部署为 `red carrot toy`（胡萝卜/红萝卜）和 `yellow potato toy`（土豆/黄色土豆）；不要写中文、逗号列表或多品类。
- 开扫前先探测 `detector.http_url` 的端口；连不上直接返回 `error`，不会原地转圈。
- 返回 `not_found / timeout / blocked / lost / error` 时如实报告，不要继续抓，也不要转去手动控制底盘搜索。

## 传感器和检测

- 只用部署配置的 RGB-D 相机（本部署是腕上 D435i：`/camera_435i/color/image_raw` + 对齐深度 `/camera_435i/aligned_depth_to_color/image_raw` + 内参）；彩色做检测，注册到彩色的深度给距离，内参来自 `camera_info` 或配置兜底。
- 检测只用 HTTP(YOLOE)，默认 `http://127.0.0.1:8790/detect`。
- 不用头部 RTSP 相机、激光雷达、腕上相机以外的相机；检测不用 scene 注册表、scene 区域解析、MCP 检测后端。导航阶段使用 `robonix/service/navigation/navigate`（Nav2 + map 定位必须在线）；扫描和最后一段 CREEP 才用底盘 twist/odom。
- 相机装在臂上：拍照/跟踪姿态由 `arm.photo_joints_deg` 控制，默认全零（初始/home 姿态）。技能只在开始时摆一次臂；底盘 arm-home guard 会把它收回 home，所以非 home 姿态不推荐。

## 请求（Find.srv）

| 字段 | 类型 | 说明 |
|---|---|---|
| `target` | string | 必填，且只能是**一个**词表里的英文品类（`red carrot toy` / `yellow potato toy`）；不能是中文、逗号/列表或多品类。 |
| `timeout_s` | float64 | 整次预算；0 = 默认 120 s。 |

## 返回（Find.srv）

| 字段 | 说明 |
|---|---|
| `success` | `status == "ready"`。 |
| `status` | `ready` / `not_found` / `blocked` / `lost` / `timeout` / `error` / `inactive`。 |
| `message` | 一句话；失败时写清原因。 |
| `label` | 找到的品类。 |
| `x,y,z,yaw` | 目标 odom 位姿（参考值；没有相机外参时是近似）。 |
| `goal_x,goal_y,goal_yaw` | READY 时狗当前停车位姿（odom）。 |
| `bearing_deg` / `range_m` | 最后一次相对测量（左正右负；水平距离）。 |
| `confidence` | 检测分数。 |
| `detail_json` | 扫描、对准、跟踪、KF、耗时、失败原因等。 |

## 内部流程

1. SCAN：在当前位置原地转，默认 45° 一步（8 步）；每步转完等 `scan_settle_s` 停稳后，先把夹爪满开→闭合扫一遍并沿途抓多帧（与抓取技能的夹爪快拍一致）：彩色帧不融合、逐帧跑 YOLOE，深度逐像素取有效值中值去掉指头遮挡。**第一次检测到有效目标就停**，不再转满一圈、也不做全局选优。转满一圈没找到直接 `not_found`，不换点扫。臂原语没有 `joint_states`/`joint_command` 时自动回退单帧。
2. NAVIGATE：用这次检测的距离/方位在 odom 下算目标点。巡航点取在目标往狗的方向退 `final_stand_off_m + cruise_margin_m + front_offset_m` 的位置，朝向面对目标；调 `robonix/service/navigation/navigate`，按 `navigation.poll_hz` 轮询状态，超时或失败就取消。
3. CREEP：导航 SUCCEEDED 后用 odom 直线以 `creep_speed_mps` 蹭到目标前缘 `final_stand_off_m`。这段专门弥补 Nav2 约 0.2 m 的到位容差；此时目标已经掉出近处相机视野，只能靠 odom。
4. ARRIVE：停车，调 `posture("sit")` 趴下，返回 `READY`。

不接导航时（`navigator=None`，只在单测/harness 里）走原来的直控 ALIGN/TRACK：KF 跟踪、直行、偏差大时原地转正，进站位环带后趴下。

失败：`not_found` / `timeout` / `blocked` / `lost` / `error`。失败一律以 **MCP 调用错误**（`isError`，文本为 `status: message`）返回，而不是正常响应里带 `success=false`——executor 判节点成败只看调用本身，响应体里的 success 拦不住 sequence 的后续节点（2026-12-11 现场：`find` 报“目标没有 map/odom 位姿”后 pick 仍被派发，原地抓空）。

## 配置

| 键 | 默认 | 说明 |
|---|---|---|
| `timeout_s` | 120 | 整次默认预算。 |
| `detector.http_url` | 空 | YOLOE 检测服务地址。 |
| `detector.http_timeout_s` | 15 | HTTP 超时；首个新 prompt 约 2–8 s。 |
| `detector.conf` | 0.25 | 检测置信度。 |
| `detector.max_detections` | 8 | 每帧最多几个候选。 |
| `detector.targets` | 空 | 允许的品类词表；请求 target 必须命中其中一个；空则接受任意单个非空 target。本部署是 `red carrot toy` / `yellow potato toy`。 |
| `perception.camera_info_contract` | `robonix/primitive/camera/intrinsics` | 彩色内参契约。 |
| `perception.T_cam_to_base` | 空 | 可选 4x4，相机光学系→base；KF 的 odom 位姿用；不给仍可相对跟踪。 |
| `arm.enabled` | true | 是否控制臂的拍照姿态。 |
| `arm.photo_joints_deg` | `[0,0,0,0,0,0]` | 拍照/跟踪时 6 个关节角（度）；默认初始/home。 |
| `gripper.enabled` | true | 扫描拍照时是否做夹爪开合多帧融合。 |
| `gripper.open_m` / `close_m` | 0.102 / 0.005 | 融合快拍的满开/闭合目标开口（米）。 |
| `gripper.frames` / `sweep_s` | 8 / 3.5 | 快拍帧数 / 从满开到闭合的扫动时长（秒）。 |
| `gripper.open_timeout_s` / `open_tol_m` | 6.0 / 0.008 | 开始扫动前把夹爪张到满开的超时与容差。 |
| `motion.stand_off_m` | 0.85 | **只在 `navigation.enabled: false`（直控跟踪）时生效**：目标最近表面距离，`stand_off_tol_m` 默认 0.15，环带 0.70–1.00。接导航时用 `navigation.final_stand_off_m`。 |
| `navigation.final_stand_off_m` | 0.25 | 抓取需要的前缘净距；固定值，不接受请求覆盖。 |
| `navigation.cruise_margin_m` | 0.35 | 巡航点在最终前缘之外留的余量。 |
| `navigation.front_offset_m` | 0.26 | 前缘相对 odom 目标点的偏移，把净距换算成 odom 距离。 |
| `motion.scan_step_deg` | 45 | 初始 360° 扫描步长。 |
| `motion.scan_settle_s` | 0.5 | 每步转完后的稳定等待。转身后机身会抖，太短会拍出运动模糊，部署里用 1.5。 |
| `motion.align_tolerance_deg` | 8 | 对准容差。 |
| `motion.heading_tol_deg` | 10 | 跟踪/到位的航向容差。 |
| `motion.approach_speed_mps` / `backoff_speed_mps` | 0.18 / 0.10 | 前进/后退速度。 |
| `motion.max_yaw_rate_rps` / `yaw_gain` | 1.0 / 1.5 | 偏航限幅和比例增益。 |
| `motion.track_rate_hz` / `detect_rate_hz` | 15 / 3 | 控制/检测频率。 |
| `motion.lost_grace_s` | 1.5 | 丢失宽限。 |
| `motion.arrival_frames` | 3 | 连续稳定帧数。 |
| `motion.kf_process_noise` / `kf_measurement_noise` / `kf_gate_m` | 0.20 / 0.20 / 1.20 | KF 噪声和跳变门限。 |
| `motion.motion_timeout_s` | 20 | 单次扫描/对准动作的超时。 |
| `motion.fast_rotate_*` | 见示例 | 高速原地转（twist_in + odom，1.2 rad/s）。 |
| `out_dir` | 空 | 可选：保存 360° 扫描的彩色帧 `.jpg` 和深度 `.npy`。 |
| `chassis.provider_id` | 空 | 多实例时去歧义；本机为 `lynx_quadruped`。 |

## 依赖与生命周期

- 经 atlas 解析：相机（rgb/depth/intrinsics）、chassis 的 `move`/`posture`/`twist_in`/`odom`、arm 的 `execute_joint_trajectory` 和（夹爪融合时）`joint_states`/`joint_command`；`navigation.enabled` 时还要 `robonix/service/navigation/navigate`。
- 目标位姿在底盘 odom 下。
- 懒激活：`CMD_INIT` 只解析配置；`CMD_ACTIVATE` 解析端点/建 ROS 节点；`CMD_DEACTIVATE` 拆干净。provider 显示 `inactive` 是正常的，第一次调用会自动激活。
- 没有底盘/相机时允许激活，但 `find` 会因无法扫视/移动而失败。
- 不抓取、不夹爪；`depth_grasp` 仍是唯一的抓取技能。

## 已知限制

- 相机必须提供对齐到彩色的深度和彩色内参（没有 `camera_info` 时必须配 `fx/fy/cx/cy` 兜底），否则框和深度有视差或量不出距离。
- 没有 `T_cam_to_base` 时目标 odom 位姿是近似；相对跟踪和站位仍然可用。
- YOLOE 的准确率取决于词表/提示词；本部署词表是 `red carrot toy` / `yellow potato toy`，请求必须命中其中一个。
- 初始 360° 没找到就直接 `not_found`；不会换点或继续找。
- 检测服务连不上时 `find` 直接返回 `error`；扫描中途掉线也会立即停，不会把连接失败当成“没看到”。
- 站位附近目标会掉出相机视野下沿，最后一段 CREEP 完全靠 odom 的目标估计；`front_offset_m` 要按实测前缘距离校准。
- 不接导航时才用 `/cmd_vel` 连续控制（直控 ALIGN/TRACK）；接导航时由 Nav2 控制，技能只在最后一段 CREEP 直发。深度闭环只在直控跟踪里用。
- 底盘 arm-home guard 会在每次底盘运动前把臂收回 home；拍照姿态建议就用 home。
- 夹爪多帧融合依赖臂原语的 `joint_states`/`joint_command`；不可用或快拍失败时回退单帧，物体被指头挡住时可能漏检或测距偏近。
- 到站位后调 `posture("sit")`；如果底盘不能趴下，返回 `error`（`sit_failed`），不会谎报 READY。
