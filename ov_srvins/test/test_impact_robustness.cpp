/*
 * Sqrt-VINS: A Sqrt-filter-based Visual-Inertial Navigation System
 * Copyright (C) 2026      David Maerki
 * Copyright (C) 2025-2026 Yuxiang Peng
 * Copyright (C) 2025-2026 Chuchu Chen
 * Copyright (C) 2025-2026 Kejian Wu
 * Copyright (C) 2018-2026 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 3.0 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this program. If not, see
 * <https://www.gnu.org/licenses/>.
 */

// Impact-aware IMU noise (Propagator::set_impact_noise) and the pose
// inflation behind the MSCKF lock-out guard (StateHelper::inflate_current_pose)
// on a synthetic State, no camera.

#include <cmath>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "initializer/InertialInitializerOptions.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "state/StateOptions.h"
#include "utils/NoiseManager.h"
#include "utils/print.h"
#include "types/Vec.h"
#include "utils/sensor_data.h"

using namespace ov_srvins;

namespace {

ov_core::ImuData imu(double t, DataType az = 9.81) {
  ov_core::ImuData m;
  m.timestamp = t;
  m.wm = Vec3::Zero();
  m.am = Vec3(0.0, 0.0, az);
  return m;
}

struct Rig {
  std::shared_ptr<State> state;
  std::shared_ptr<Propagator> prop;

  Rig() {
    ov_core::Printer::setPrintLevel("WARNING");
    StateOptions so;
    so.do_fej = false;
    so.num_cameras = 1;
    InertialInitializerOptions io;
    state = std::make_shared<State>(so, io);
    state->is_initialized = true;
    state->timestamp = 0.0;
    VecX prior = VecX::Ones(15) * 0.01;
    StateHelper::set_initial_imu_square_root_covariance(state, prior);
    NoiseManager noises;
    prop = std::make_shared<Propagator>(noises, 9.81);
  }

  /// 200 Hz IMU at rest over [0, t_end]; `spike_at` puts a 60 m/s^2 sample there
  void feed(double t_end, double spike_at = -1) {
    for (int k = 0; k * 0.005 <= t_end + 1e-9; k++) {
      const double t = k * 0.005;
      const bool spike = spike_at >= 0 && std::abs(t - spike_at) < 1e-9;
      prop->feed_imu(imu(t, spike ? 60.0 : 9.81), -1);
    }
  }

  /// Covariance of the whole state (a variable spanning all of it)
  MatX full_cov() {
    auto all = std::make_shared<ov_type::Vec>(state->get_state_size());
    all->set_local_id(0);
    return StateHelper::get_marginal_covariance(state, {all});
  }
};

} // namespace

TEST(ImpactNoise, ScaleFollowsTheSpikeAndItsHoldWindow) {
  Rig rig;
  rig.prop->set_impact_noise(15.0, 10.0, 0.02);
  EXPECT_EQ(rig.prop->impact_noise_scale(imu(0.000), imu(0.005)), 1.0);
  // one end of the interval spikes (|a| - g = 25 m/s^2)
  EXPECT_EQ(rig.prop->impact_noise_scale(imu(0.005), imu(0.010, 34.81)), 100.0);
  // calm again, but within the 20 ms hold
  EXPECT_EQ(rig.prop->impact_noise_scale(imu(0.010, 34.81), imu(0.015)), 100.0);
  EXPECT_EQ(rig.prop->impact_noise_scale(imu(0.025), imu(0.030)), 100.0);
  // hold over (last spike at 0.015)
  EXPECT_EQ(rig.prop->impact_noise_scale(imu(0.040), imu(0.045)), 1.0);
  // a dip below gravity counts as well (|a| - g = -7.6)
  rig.prop->set_impact_noise(5.0, 10.0, 0.0);
  EXPECT_EQ(rig.prop->impact_noise_scale(imu(0.100), imu(0.105, -2.19)), 100.0);
}

TEST(ImpactNoise, OffByDefault) {
  Rig rig;
  EXPECT_EQ(rig.prop->impact_noise_scale(imu(0.0), imu(0.005, 80.0)), 1.0);
}

TEST(ImpactNoise, SpikeInflatesThePropagatedVelocityCovariance) {
  // the same second of IMU, once calm-noise and once with impact noise; a
  // tight attitude prior so the gravity coupling does not hide the spike
  DataType var[2];
  for (int on = 0; on < 2; on++) {
    Rig rig;
    VecX prior = VecX::Ones(15) * 1e-3;
    prior.head(3) *= 0.1;
    StateHelper::set_initial_imu_square_root_covariance(rig.state, prior);
    if (on)
      rig.prop->set_impact_noise(15.0, 10.0, 0.03);
    rig.feed(1.2, 0.5);
    rig.prop->propagate_and_clone(rig.state, 1.0);
    StateHelper::marginalize(rig.state);
    var[on] = rig.full_cov().block(rig.state->imu->v()->id(),
                                   rig.state->imu->v()->id(), 3, 3)
                  .trace();
  }
  EXPECT_GT(var[1], 1.5 * var[0]) << var[0] << " vs " << var[1];
}

TEST(LockoutGuard, InflationMovesTheCurrentPoseAndItsCloneTogether) {
  Rig rig;
  rig.feed(1.2);
  rig.prop->propagate_and_clone(rig.state, 1.0);
  // as VioManager does before the updates; leaves U_ square again (right
  // after cloning it is not, and the covariance read below would be wrong)
  StateHelper::marginalize(rig.state);
  auto clone = rig.state->clones_IMU.at(rig.state->timestamp);
  const int q = rig.state->imu->q()->id(), p = rig.state->imu->p()->id(),
            v = rig.state->imu->v()->id(), cq = clone->q()->id(),
            cp = clone->p()->id();
  const MatX P0 = rig.full_cov();
  const DataType sr = 0.02, sp = 0.05, sv = 0.2;
  StateHelper::inflate_current_pose(rig.state, sr, sp, sv);
  const MatX dP = rig.full_cov() - P0;
  const DataType tol = 1e-5;
  const Mat3 I = Mat3::Identity();
  auto blk = [&](int a, int b) -> Mat3 { return dP.block(a, b, 3, 3); };
  EXPECT_LT((blk(q, q) - sr * sr * I).norm(), tol);
  EXPECT_LT((blk(p, p) - sp * sp * I).norm(), tol);
  EXPECT_LT((blk(v, v) - sv * sv * I).norm(), tol);
  EXPECT_LT((blk(cq, cq) - sr * sr * I).norm(), tol);
  EXPECT_LT((blk(cp, cp) - sp * sp * I).norm(), tol);
  // IMU and clone pose are moved by the same error: fully correlated
  EXPECT_LT((blk(q, cq) - sr * sr * I).norm(), tol);
  EXPECT_LT((blk(p, cp) - sp * sp * I).norm(), tol);
  // velocity independently of the pose, and nothing else changes
  EXPECT_LT(blk(v, q).norm() + blk(v, p).norm(), tol);
  MatX rest = dP;
  for (int a : {q, p, v, cq, cp})
    for (int b : {q, p, v, cq, cp})
      rest.block(a, b, 3, 3).setZero();
  EXPECT_LT(rest.cwiseAbs().maxCoeff(), tol);
}

