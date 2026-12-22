# skill-object-seek-rbnx

单目标发现-接近技能。用户说“在某区域/附近找某物体”“找X”“找到X抓起来”时，pilot 应先导航到目标区域，再调用 `object_seek.search_find` 用相机找；不要自己用相机快照 + 底盘转动人工找。当前方案：

- 感知只用部署配置的 RGB-D 相机（本部署是腕上 D435i）：彩色做检测，对齐到彩色的深度给距离，`camera_info`/`intrinsics` 给内参；
- 检测只用 HTTP(YOLOE)：默认 `http://127.0.0.1:8790/detect`；
- 每次请求只给一个英文品类；词表固定在 `detector.targets`，本部署为 `red carrot toy`（胡萝卜/红萝卜）和 `yellow potato toy`（土豆）；
- 当前位置转着找，第一次看到目标就停；每次扫描拍照时先把夹爪满开→闭合扫一遍，沿途抓多帧，彩色帧不融合、逐帧检测，深度逐像素取中值去掉指头遮挡（与抓取技能的夹爪快拍同一套做法）；转满一圈没找到直接 `not_found`；找到后把目标前方的巡航点交给导航服务，再用 odom 直线蹭到前缘净距（固定 0.25 m），停车趴下；
- 只负责“找到并走到站位趴下”，抓取仍然交给 `depth_grasp.pick_pick`；要带到别的区域放下，抓取后再导航到目标区域并调用 `depth_grasp.pick_put_down`。

## 典型任务链路

用户说“导航去茶水间，在附近找到胡萝卜，走过去抓起来，带到 test 区域放下”：

1. `scene.scene_list_regions` / `scene.scene_goal_region` 解析区域目标位，`nav2.navigation_navigate` 导航到茶水间。
2. 到达后调用 `object_seek.search_find({"target": "red carrot toy", "timeout_s": 0})`；`scene.scene_find` 只查已登记物体，返回空不代表附近没有，必须用本技能找。
3. 返回 READY 后直接调用 `depth_grasp.pick_pick(object_name="胡萝卜")`，不要先单独 observe。
4. 抓取后导航到 test 区域，调用 `depth_grasp.pick_put_down` 放下。

`object_seek` 平时显示 `inactive` 是懒激活，第一次调用会自动激活，可直接调用。

## 依赖的原语

| 契约 | 用途 |
|---|---|
| `robonix/primitive/camera/rgb` | 彩色检测 |
| `robonix/primitive/camera/depth` | 距离（必须对齐到彩色） |
| `robonix/primitive/camera/intrinsics` | 彩色内参 |
| `robonix/primitive/chassis/move` / `posture` | 站立/趴下/兜底移动 |
| `robonix/primitive/chassis/twist_in` / `odom` | 搜索旋转的 `/cmd_vel` 和 odom |
| `robonix/service/navigation/navigate` | 到站位的运动（Nav2 + 速度守卫） |
| `robonix/primitive/arm/execute_joint_trajectory` | 拍照姿态（可选） |

目标位置在底盘 odom 下；goal 也以 odom 帧下发，Nav2 自己经 TF 转到 map，所以需要 navigation/map 定位在线。`T_cam_to_base` 可选；配了 `camera_height_m` 才把深度斜距换算成地面距离。

## 检测服务

YOLOE `/detect` 接口：

```json
POST /detect
{"target": "red carrot toy", "conf": 0.25, "max_detections": 8,
 "image_jpeg_b64": "..."}
->
{"detections": [{"label": "red carrot toy", "score": 0.82,
                 "bbox": [x0, y0, x1, y1]}],
 "count": 1, "target": "red carrot toy"}
```

YOLOE 文本编码器英文训练，target 用英文。同一 target 连续调用约 0.5 s，新 prompt 首次约 2–8 s。

技能开扫前会先探测 `http_url` 的端口；连不上直接返回 `error`。扫描中途检测调用失败也会立即停，不会把连接失败当成“没看到”。

## 它怎么工作

1. SCAN：在当前位置原地转，默认 45° 一步；每步先把夹爪从满开扫到闭合（`gripper` 配置），同一位姿抓多帧：彩色帧不融合、逐帧送 YOLOE 检测，深度逐像素取有效值中值去掉指头遮挡，再用融合深度定位；第一次有效检测就停，不再转满一圈/全局选优。转满一圈没找到直接 `not_found`。臂原语没有 `joint_states`/`joint_command` 时自动退回单帧。
2. NAVIGATE：用这次检测的距离/方位在 odom 下算目标点；巡航点取在目标往狗的方向退 `final_stand_off_m + cruise_margin_m + front_offset_m` 的位置，朝向面向目标；调 `robonix/service/navigation/navigate`，按 `navigation.poll_hz` 轮询 status，超时或失败就取消。
3. CREEP：导航 SUCCEEDED 后，用 odom 直线以 `creep_speed_mps` 蹭到目标前缘 `final_stand_off_m`（固定 0.25 m）；这段专门弥补 Nav2 的 0.2 m 到位容差。
4. ARRIVE：停车，调 `posture("sit")`，返回 `READY`。

不接导航时（独立 harness/单测里 `navigator=None`）仍保留原来的直控 ALIGN/TRACK：KF 跟踪目标、直行 + 偏差大时原地转正，到站位环带趴下。

## 配置和构建

完整键表见 [`CAPABILITY.md`](CAPABILITY.md)，示例见 [`config.example.yaml`](config.example.yaml)。

```bash
bash scripts/build.sh      # rbnx codegen
bash scripts/start.sh      # exec python3 -m object_seek_skill.atlas_bridge
bash scripts/stop.sh
```

技能是懒激活的：boot 后 `INACTIVE`，第一次 `find` 调用前 executor 才 `CMD_ACTIVATE`。

## 测试

```bash
cd skill-object-seek-rbnx
python3 -m unittest discover -s tests -t . -v
```

纯单测：首次检测即停/满圈 not_found、对准、KF、直行/原地转正跟踪到位、趴下、not_found/lost/timeout/blocked、detector 解析、配置、深度/方位/距离。不依赖 ROS、atlas、codegen 或模型。

## 已知限制

- 相机必须提供对齐到彩色的深度和彩色内参（或配 `fx/fy/cx/cy` 兜底），否则框和深度有视差或量不出距离。
- 没有 `T_cam_to_base` 时目标 odom 位姿是近似，但相对跟踪仍可用。
- YOLOE 的准确率取决于词表/提示词；请求必须命中 `detector.targets` 中的一个（本部署是 `red carrot toy` / `yellow potato toy`）。
- 转满一圈没找到就直接停，不会换点。
- 站位附近相机看不到目标（近处低于视场下沿），最后一段 CREEP 完全靠 odom 的目标估计；`front_offset_m` 要按实测量到的前缘距离校准。
- 底盘 arm-home guard 会在每次底盘运动前把臂收回 home；拍照姿态建议就用 home。
- 夹爪多帧融合依赖臂原语的 `joint_states`/`joint_command` 话题；不可用或快拍失败时回退单帧，物体被指头挡住时仍可能漏检/测距偏近。
- 到站位后 `posture("sit")` 失败会返回 `error`，不会谎报 READY。
