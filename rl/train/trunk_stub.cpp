// Built when the CUDA toolkit is not available: the fused trunk is off.
#include "trunk_fn.hpp"
namespace florent_rl {
bool fused_trunk_built() { return false; }
torch::Tensor fused_trunk(const torch::Tensor&, const torch::Tensor&) { TORCH_CHECK(false, "fused trunk not built"); }
torch::Tensor fused_critic(const torch::Tensor&, const torch::Tensor&) { TORCH_CHECK(false, "fused critic not built"); }
bool copy_rows(const void*, long, const torch::Tensor&, void*, long, const torch::Tensor&, long) { return false; }
void critic_forward_ctas(int) {}
bool unpack_rows(const torch::Tensor&, const torch::Tensor&, long, torch::Tensor&) { return false; }
bool rollout_setup(const std::vector<RolloutJobPtrs>&, int, const std::vector<int>&, const std::vector<float>&, const std::vector<int>&, float, int) { return false; }
bool rollout_launch(const int*, const int*, const int*, const int*, long, const void*, long, const void*, long, void*, long, void*, long, float*, long) { return false; }
}
