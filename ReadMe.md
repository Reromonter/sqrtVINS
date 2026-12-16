# ${\sqrt{\rm VINS}}$

[![ROS 1 Workflow](https://github.com/rpng/open_vins/actions/workflows/build_ros1.yml/badge.svg)](https://github.com/rpng/open_vins/actions/workflows/build_ros1.yml)
[![ROS 2 Workflow](https://github.com/rpng/open_vins/actions/workflows/build_ros2.yml/badge.svg)](https://github.com/rpng/open_vins/actions/workflows/build_ros2.yml)
[![ROS Free Workflow](https://github.com/rpng/open_vins/actions/workflows/build.yml/badge.svg)](https://github.com/rpng/open_vins/actions/workflows/build.yml)

<p align="center">
  <img src="ov_srvins/demo/Peng2025TRO.gif" alt="VINS Motion Tracking Demo" width="480"/>
</p>

**This fork adds a sun sensor and leg odometry to the filter** and makes it hold up on long runs on a Raspberry Pi. It is
the version used on the LunarLeaper robot, on ROS 2. See [Changes in this fork](#changes-in-this-fork) for the full
list. The original is [rpng/sqrtVINS](https://github.com/rpng/sqrtVINS).

Welcome to the ${\sqrt{\rm VINS}}$ project! This repository provides the first open-source implementation of a robust and efficient square-root filter (SRF)-based visual-inertial navigation system (VINS), see [arXiv](https://arxiv.org/abs/2510.10346). 
Extended from [OpenVINS](https://github.com/rpng/open_vins), unlike conventional EKF- or MSCKF-based systems, ${\sqrt{\rm VINS}}$ leverages a novel LLT-based SRF update to preserve the triangular structure of the covariance matrix, ensuring numerical stability, guaranteed positive semi-definiteness, and efficient memory usage. This makes it especially well-suited for embedded robotic platforms and systems constrained by limited precision.

Key highlights of ${\sqrt{\rm VINS}}$ include:

⚡ Ultra-fast and stable filtering – runs efficiently wih 32-bit single-precision on embedded hardware (e.g., Jetson Nano in 5W mode with single thread (<1 GHz CPU)).

🧮 Cholesky (LLT)-based SRF update – fully exploits system structure to achieve significant speedups over canonical SRFs.

🚀 Dynamic initialization – recovers minimal states without triangulating 3D features, enabling reliable startup even in extreme conditions (as small as a 100 ms time window).


## Dependences
* ROS
* Eigen
* OpenCV

## Getting Started
### Run in Native System with EurocMav Dataset (Ubuntu 20.04 + ROS1 as Example)
```shell
# Step 1: Create the workspace
mkdir -p sqrt_vins_ws/src && cd sqrt_vins_ws/src
git clone https://github.com/rpng/sqrtVINS.git

# Step 2: Build 
catkin build

# Step 3: Download eurocmav rosbag(https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) in $HOME/datasets/euroc_mav or change the path in /ov_srvins/launch/serial.launch accordingly

# Step 4: Run the launch file
source devel/setup.bash
roslaunch ov_srvins serial.launch
```

### Docker Support
As the code base is extended from [OpenVINS](https://github.com/rpng/open_vins), the dockcer support can refer to OpenVINS's [doc](https://docs.openvins.com/dev-docker.html).

### Generate Results with Scripts
Please refer to ``src/srf_init/ov_srvins/scripts/run_abtest.sh``

## Changes in this fork

Every new option has a default in `ov_srvins/src/core/VioManagerOptions.h`, or `InertialInitializerOptions.h` for the
initialization, with a comment on what it does. Both new sensors are off by default and need ROS 2.

### Sun sensor update

`UpdaterSunSensor`, on with `try_sun_sensor: true`. Visual-inertial odometry cannot observe its heading. A measured sun
direction and the known position of the sun correct it.

- Reads `geometry_msgs/Vector3Stamped` (sun direction in the sensor frame) from `topic_sun`, by default
  `/sun_sensor/measurement`.
- `sun_azimuth_deg` and `sun_elevation_deg` give the sun position. It is fixed for the whole run.
- `up_sun_yaw_only` corrects the heading only and leaves roll and pitch to gravity.
- `calib_sun_align` estimates the angle between the filter's world frame and east-north-up. `sun_init_heading` instead
  turns the world frame onto east-north-up at the first reading.
- `up_sun_time_align`, `up_sun_robust` and `up_sun_recover_after_s` make the update robust: readings are moved to the
  time of the state with the gyro, outliers are down-weighted, and the heading uncertainty is inflated when every reading
  has been rejected for too long.

### Leg velocity update

`UpdaterLegVelocity`, on with `try_leg_velocity: true`. A foot on the ground does not move, so the joint angles and
speeds of its leg give the velocity of the body.

- Reads `sensor_msgs/JointState` with position, velocity and effort from `topic_joint_states`, by default
  `/quadruped/joint_states`.
- `legs/LegKinematics` solves closed-loop legs. `up_leg_mechanism_file` describes the leg geometry;
  `ov_srvins/test/data/leg_mechanism_bwl.yaml` is an example.
- Ground contact is detected from the motor torques, so no foot sensors are needed.
- `up_leg_before_visual` applies the update before the visual one.

### Image preprocessing and tracking

- `downsample_scale` takes any image scale. `gaussian_blur_cameras` and `gaussian_blur_ksize` blur independently of it.
  `downsample_cameras: true` still means half resolution, but no longer blurs.
- `ransac_max_iters` caps the outlier check of the tracker, which limits the slowest frames.
- `odom_publish_rate_hz` (ROS parameter) limits the rate of the published odometry.

### Robustness

- The IMU subscription queues 2000 samples, 5 s at 400 Hz. A slow frame used to drop IMU data, now it arrives late.
- The zero-velocity test solves a system of at most 12 columns instead of one that grows with the number of IMU samples.
  After a gap it used to take seconds.
- `init_dyn_max_bg` rejects a dynamic initialization with an implausible gyroscope bias.

### Logging and fixes

- `log_input_impact: true` prints one `[IMPACT]` line per frame: the information each input added to the state.
- One `[FLOW]` line per frame and camera: how far the features moved since the last frame.
- The published feature clouds had three times too many points.
- Compile fixes for ROS 2 Humble.

### Tests

Four test programs in `ov_srvins/test`, run in a colcon workspace:

```shell
colcon build --packages-up-to ov_srvins --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
colcon test --packages-select ov_srvins && colcon test-result --verbose
```

### Branches

Not merged into `main`:

| Branch | Adds |
|---|---|
| `feat/timing-breakdown` | `log_timing`: one `[TIMING]` line per frame with the time of each step |
| `feat/rejection-log` | One `[REJ]` line per visual update: how many features were rejected and why |
| `lunar/sparse-keyframes` | Visual updates on selected frames only, motion prior for the tracker, serial runner ([#9](https://github.com/Reromonter/sqrtVINS/pull/9), [#10](https://github.com/Reromonter/sqrtVINS/pull/10)) |

### Known issues

Each has a fix in an open pull request. They are not merged, because the thesis results were made without them.

Affect the estimate:

- The first sun reading is trusted without a check, and `sun_init_heading` leaves the filter certain about it
  ([#15](https://github.com/Reromonter/sqrtVINS/pull/15)).
- `sun_align_yaw_deg` falls back to 0 after a failed dynamic initialization
  ([#12](https://github.com/Reromonter/sqrtVINS/pull/12)).
- A sun direction of zero length or from behind the sensor is accepted
  ([#13](https://github.com/Reromonter/sqrtVINS/pull/13)).
- Recovering the heading ignores landmarks stored in the world frame, which only matters for a global `feat_rep_slam`
  ([#14](https://github.com/Reromonter/sqrtVINS/pull/14)).
- Consecutive leg updates count the same joint samples more than once. The fix needs `up_leg_sigma_v` to be retuned
  ([#17](https://github.com/Reromonter/sqrtVINS/pull/17)).
- A pause between two rejected readings counts towards the recovery time of the sun and leg updates
  ([#18](https://github.com/Reromonter/sqrtVINS/pull/18)).

Other:

- Joint states pile up until the filter is initialized ([#16](https://github.com/Reromonter/sqrtVINS/pull/16)).
- `up_leg_max_age_s` has no effect ([#19](https://github.com/Reromonter/sqrtVINS/pull/19)).
- Joint states must keep the same order and number of joints ([#20](https://github.com/Reromonter/sqrtVINS/pull/20)).
- The sun buffer is read once without its lock ([#21](https://github.com/Reromonter/sqrtVINS/pull/21)).
- A wrong `up_sun_extrinsic_rpy_deg` or leg mechanism file is not reported clearly
  ([#22](https://github.com/Reromonter/sqrtVINS/pull/22), [#23](https://github.com/Reromonter/sqrtVINS/pull/23)).

## Credit / Licensing

This code was written by the [Robot Perception and Navigation Group (RPNG)](https://sites.udel.edu/robot/) at the
University of Delaware. If you have any issues with the code please open an issue on our github page with relevant
implementation details and references. For researchers that have leveraged or compared to this work, please cite the
following:

```txt
@InProceedings{Peng2024ICRA,
  title     = {Ultrafast Square-Root Filter-based VINS}, 
  author    = {Peng, Yuxiang and Chen, Chuchu and Huang, Guoquan},
  booktitle = {International Conference on Robotics and Automation (ICRA)},
  year      = {2024},
  address   = {Yokohama, Japan},
  month     = {may}
}

@Article{Peng2025TRO,
  title     = {sqrt-VINS: Robust and Ultrafast Square-Root Filter-based 3D Motion Tracking},
  author    = {Peng, Yuxiang and Chen, Chuchu and Wu, Kejian and Huang, Guoquan},
  journal   = {IEEE Transactions on Robotics (TRO)},
  year      = {2025},
  month     = {oct},
  url       = {https://ieeexplore.ieee.org/document/11219345}
}
```

The codebase is licensed under the [GNU Lesser General Public License v3 (LGPL-3.0)](https://www.gnu.org/licenses/lgpl-3.0.txt). You must preserve the copyright and license notices in your derivative work. If you modify the library itself, you must make those modifications available under the same license. You may link this library into your own programs (including proprietary software), provided that users are able to replace or relink with a modified version of the library. ([See this](https://choosealicense.com/licenses/lgpl-3.0/); this is not legal advice.)


