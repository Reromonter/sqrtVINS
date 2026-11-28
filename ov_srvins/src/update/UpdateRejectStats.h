#ifndef OV_SRVINS_UPDATE_REJECT_STATS_H
#define OV_SRVINS_UPDATE_REJECT_STATS_H

#include <algorithm>
#include <vector>

namespace ov_srvins {

/**
 * @brief Per-call bookkeeping of why features were dropped by an updater.
 *
 * Logging only: the updaters fill it at each feature_vec.erase() and never read
 * it back, so it has no effect on any update decision.
 */
struct UpdateRejectStats {
  int cand = 0;   ///< feature_vec.size() on entry
  int ct = 0;     ///< too few measurements at clone times
  int tri = 0;    ///< triangulation / Gauss-Newton refinement failed
  int jac = 0;    ///< get_feature_jacobian_full() failed (negative depth)
  int reproj = 0; ///< iterative mode: reprojection above init_max_reproj
  int chi2 = 0;   ///< chi2 gate (or StateHelper::initialize's gate)
  int used = 0;   ///< feature_vec.size() at the end
  bool iterative = false;
  /// chi2 / (chi2_multipler * chi2_check) of every feature that reached the gate
  std::vector<double> ratios;

  void reset(int n_cand, bool is_iterative) {
    cand = n_cand;
    ct = tri = jac = reproj = chi2 = used = 0;
    iterative = is_iterative;
    ratios.clear();
  }

  double ratio_max() const {
    return ratios.empty() ? 0.0
                          : *std::max_element(ratios.begin(), ratios.end());
  }

  double ratio_median() const {
    if (ratios.empty())
      return 0.0;
    std::vector<double> r = ratios;
    const size_t mid = r.size() / 2;
    std::nth_element(r.begin(), r.begin() + mid, r.end());
    if (r.size() % 2 == 1)
      return r[mid];
    const double upper = r[mid];
    const double lower = *std::max_element(r.begin(), r.begin() + mid);
    return 0.5 * (lower + upper);
  }
};

} // namespace ov_srvins

#endif // OV_SRVINS_UPDATE_REJECT_STATS_H
