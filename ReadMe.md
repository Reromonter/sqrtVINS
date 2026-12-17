# ${\sqrt{\rm VINS}}$

[![ROS 1 Workflow](https://github.com/rpng/open_vins/actions/workflows/build_ros1.yml/badge.svg)](https://github.com/rpng/open_vins/actions/workflows/build_ros1.yml)
[![ROS 2 Workflow](https://github.com/rpng/open_vins/actions/workflows/build_ros2.yml/badge.svg)](https://github.com/rpng/open_vins/actions/workflows/build_ros2.yml)
[![ROS Free Workflow](https://github.com/rpng/open_vins/actions/workflows/build.yml/badge.svg)](https://github.com/rpng/open_vins/actions/workflows/build.yml)

<p align="center">
  <img src="ov_srvins/demo/Peng2025TRO.gif" alt="VINS Motion Tracking Demo" width="480"/>
</p>

**This fork adds a sun sensor and leg odometry to the filter** and makes it survive long runs on a Raspberry Pi. It is the
version used on the LunarLeaper robot, on ROS 2. See [Changes in this fork](#changes-in-this-fork) for the full list. The
original is [rpng/sqrtVINS](https://github.com/rpng/sqrtVINS).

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

The fork adds two sensors to the filter, a sun sensor and leg odometry, and makes it survive long runs on a small
computer. Both sensors are off by default and need ROS 2.

### Estimator

**Sun sensor update.** Visual-inertial odometry cannot observe its heading, so the heading drifts. A measured sun direction
and the known position of the sun correct it. Turn it on with `try_sun_sensor: true`.

| Option | Default | What it does |
|---|---|---|
| `topic_sun` | `/sun_sensor/measurement` | Sun direction in the sensor frame, `geometry_msgs/Vector3Stamped` |
| `sun_azimuth_deg`, `sun_elevation_deg` | `0`, `45` | Position of the sun, fixed for the whole run |
| `up_sun_extrinsic_rpy_deg` | `[0, 0, 0]` | Orientation of the sensor in the IMU frame |
| `up_sun_yaw_only` | `false` | Corrects the heading only and leaves roll and pitch to gravity |
| `calib_sun_align` | `false` | Estimates the angle between the world frame of the filter and east-north-up |
| `sun_init_heading` | `false` | Turns the world frame onto east-north-up at the first reading. Use it with `calib_sun_align` off |
| `up_sun_time_align` | `false` | Moves each reading to the time of the state with the gyroscope |
| `up_sun_robust` | `false` | Gives outliers less weight instead of rejecting them |
| `up_sun_recover_after_s` | `0` (off) | Trusts the heading less when every reading has been rejected for this long |

**Leg velocity update.** A foot on the ground does not move, so the joint angles and speeds of its leg give the velocity of
the body. Ground contact is detected from the motor torques, so no foot sensors are needed. Turn it on with
`try_leg_velocity: true`.

| Option | Default | What it does |
|---|---|---|
| `topic_joint_states` | `/quadruped/joint_states` | Position, velocity and effort of the joints, `sensor_msgs/JointState` |
| `up_leg_mechanism_file` | `leg_mechanism.yaml` | Geometry of the legs, also for closed-loop legs. Example: [`leg_mechanism_bwl.yaml`](ov_srvins/test/data/leg_mechanism_bwl.yaml) |
| `up_leg_R_BtoI`, `up_leg_p_BinI` | identity, zero | Pose of the body in the IMU frame |
| `up_leg_sigma_v` | `0.1` | Noise of the velocity of one leg in m/s |
| `up_leg_before_visual` | `true` | Applies the update before the visual one, so features are checked against a better velocity |
| `up_leg_recover_after_s` | `1.0` | Trusts the velocity less when every leg has been rejected for this long |

**Check of the dynamic initialization.** `init_dyn_max_bg` rejects an initialization with an implausible gyroscope bias and
tries again with the next images. It is off by default.

### Long runs on a small computer

**No lost IMU data.** The node kept only 5 IMU messages, so a slow frame left a gap in the data. It now keeps 2000, which
is 5 s at 400 Hz, and late data is still used.

**Fast zero-velocity test.** The test solved a system that grows with the number of IMU samples and could take seconds
after a gap. It now solves one with at most 12 columns. The result is the same.

**Limits on the computing time.** `ransac_max_iters` caps the outlier check of the tracker, which limits the slowest
frames. The ROS parameter `odom_publish_rate_hz` limits the rate of the published odometry. Both keep the upstream
behavior by default.

### What is different when you use it

These also apply with both sensors off:

| | Upstream | This fork |
|---|---|---|
| Image resolution | full or half, `downsample_cameras` | any scale, `downsample_scale`. `downsample_cameras: true` still means half |
| Blur | always when downsampling, never otherwise | separate, `gaussian_blur_cameras` and `gaussian_blur_ksize`. Off by default, also when downsampling |
| IMU queue | 5 messages | 2000 messages |
| Log | | one `[FLOW]` line per frame: how far the features moved in the image |
| Information per input | | `log_input_impact: true` prints one `[IMPACT]` line per frame: what each input added to the state |

### Small fixes

- The time stamps of the ROS 2 output are converted in double precision. In a single-precision build they were rounded to
  steps of 128 s.
- The published feature clouds no longer have three times too many points.
- The code compiles on ROS 2 Humble.

### Where to look in the code

All paths are in [`ov_srvins/`](ov_srvins).

| File | Content |
|---|---|
| [`src/core/VioManagerOptions.h`](ov_srvins/src/core/VioManagerOptions.h) | New options with their defaults and a comment. `init_dyn_max_bg` is in [`InertialInitializerOptions.h`](ov_srvins/src/initializer/InertialInitializerOptions.h), `calib_sun_align` in [`StateOptions.h`](ov_srvins/src/state/StateOptions.h) |
| [`src/update/UpdaterSunSensor.cpp`](ov_srvins/src/update/UpdaterSunSensor.cpp) | Sun sensor update |
| [`src/update/UpdaterLegVelocity.cpp`](ov_srvins/src/update/UpdaterLegVelocity.cpp) | Leg velocity update |
| [`src/legs/LegKinematics.cpp`](ov_srvins/src/legs/LegKinematics.cpp) | Kinematics of closed-loop legs |
| [`src/utils/ImagePreprocess.cpp`](ov_srvins/src/utils/ImagePreprocess.cpp) | Blur and downsampling |
| [`src/state/InputImpact.cpp`](ov_srvins/src/state/InputImpact.cpp) | The `[IMPACT]` log line |
| [`test/`](ov_srvins/test) | Tests of the parts above |

Run the tests in a colcon workspace:

```shell
colcon build --packages-up-to ov_srvins --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
colcon test --packages-select ov_srvins && colcon test-result --verbose
```

### Known issues

Each has a fix in an open pull request. They are not merged, because the thesis results were made without them.

| Issue | Affects the estimate | Fix |
|---|---|---|
| The first sun reading is trusted without a check, and `sun_init_heading` leaves the filter certain about it | yes | [#15](https://github.com/Reromonter/sqrtVINS/pull/15) |
| `sun_align_yaw_deg` falls back to 0 after a failed dynamic initialization | yes | [#12](https://github.com/Reromonter/sqrtVINS/pull/12) |
| A sun direction of zero length or from behind the sensor is accepted | yes | [#13](https://github.com/Reromonter/sqrtVINS/pull/13) |
| Recovering the heading ignores landmarks stored in the world frame | only with a global `feat_rep_slam` | [#14](https://github.com/Reromonter/sqrtVINS/pull/14) |
| Consecutive leg updates count the same joint samples more than once. With the fix, `up_leg_sigma_v` has to be tuned again | yes | [#17](https://github.com/Reromonter/sqrtVINS/pull/17) |
| A pause between two rejected readings counts towards the recovery time of the sun and leg updates | yes | [#18](https://github.com/Reromonter/sqrtVINS/pull/18) |
| Joint states pile up until the filter is initialized | no | [#16](https://github.com/Reromonter/sqrtVINS/pull/16) |
| `up_leg_max_age_s` has no effect | no | [#19](https://github.com/Reromonter/sqrtVINS/pull/19) |
| Joint states must keep the same order and number of joints | no | [#20](https://github.com/Reromonter/sqrtVINS/pull/20) |
| The sun buffer is read once without its lock | no | [#21](https://github.com/Reromonter/sqrtVINS/pull/21) |
| A wrong `up_sun_extrinsic_rpy_deg` or leg mechanism file is not reported clearly | no | [#22](https://github.com/Reromonter/sqrtVINS/pull/22), [#23](https://github.com/Reromonter/sqrtVINS/pull/23) |

### Not merged

| Branch | Adds |
|---|---|
| `feat/timing-breakdown` | `log_timing`: one `[TIMING]` line per frame with the time of each step |
| `feat/rejection-log` | One `[REJ]` line per visual update: how many features were rejected and why |
| `lunar/sparse-keyframes` | Visual updates on selected frames only, motion prior for the tracker, serial runner ([#9](https://github.com/Reromonter/sqrtVINS/pull/9), [#10](https://github.com/Reromonter/sqrtVINS/pull/10)) |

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


