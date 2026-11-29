// Adam with one fused CUDA kernel for all parameters (at::_fused_adam_, the
// kernel behind PyTorch's Adam(fused=True)), and a gradient-norm clip with a
// handful of multi-tensor kernels.
//
// libtorch's torch::optim::Adam updates parameter by parameter (~10 small
// kernels each); with a few hundred parameter tensors a step is thousands of
// launches. Same update rule as torch::optim::Adam (no weight decay, no
// amsgrad): per-parameter step counts, parameters without a gradient this
// step are skipped (their moments and step count untouched), state created
// on a parameter's first gradient. On the CPU the same math runs per tensor.
#pragma once
#include <torch/torch.h>

#include <vector>

namespace florent_rl {

class FusedAdam {
public:
    explicit FusedAdam(std::vector<torch::Tensor> params, double lr = 1e-3, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8)
        : params_(std::move(params)), m_(params_.size()), v_(params_.size()), step_(params_.size()), lr_(lr), b1_(beta1), b2_(beta2), eps_(eps) {}
    void set_lr(double lr) { lr_ = lr; }
    double lr() const { return lr_; }
    const std::vector<torch::Tensor>& params() const { return params_; }
    void zero_grad() {                       // as Optimizer::zero_grad(): gradients set to none
        for (auto& p : params_) if (p.mutable_grad().defined()) p.mutable_grad() = torch::Tensor();
    }
    void step() {
        torch::NoGradGuard ng;
        std::vector<torch::Tensor> P, G, M, V, S;
        for (size_t i = 0; i < params_.size(); i++) {
            auto& p = params_[i];
            const auto& g = p.grad();
            if (!g.defined()) continue;
            if (!m_[i].defined()) {
                m_[i] = torch::zeros_like(p, torch::MemoryFormat::Preserve);
                v_[i] = torch::zeros_like(p, torch::MemoryFormat::Preserve);
                step_[i] = torch::zeros({}, p.options().dtype(torch::kFloat32));
            }
            P.push_back(p); G.push_back(g); M.push_back(m_[i]); V.push_back(v_[i]); S.push_back(step_[i]);
        }
        if (P.empty()) return;
        if (P[0].is_cuda()) {
            at::_foreach_add_(S, 1);                 // the kernel reads the already-incremented step (as torch.optim.Adam)
            at::_fused_adam_(P, G, M, V, /*max_exp_avg_sqs=*/{}, S, lr_, b1_, b2_, /*weight_decay=*/0.0, eps_,
                             /*amsgrad=*/false, /*maximize=*/false);
            // the fused kernel does not bump version counters: do it, so caches keyed
            // on them (TeacherImpl::inference_flat) see the new weights
            for (auto& p : P) torch::autograd::impl::bump_version(p);
            return;
        }
        for (size_t i = 0; i < P.size(); i++) {      // CPU: torch::optim::Adam's update
            S[i].add_(1);
            const double t = S[i].item<double>();
            const double bc1 = 1 - std::pow(b1_, t), bc2 = 1 - std::pow(b2_, t);
            M[i].mul_(b1_).add_(G[i], 1 - b1_);
            V[i].mul_(b2_).addcmul_(G[i], G[i], 1 - b2_);
            auto denom = (V[i].sqrt() / std::sqrt(bc2)).add_(eps_);
            P[i].addcdiv_(M[i], denom, -lr_ / bc1);   // (in-place op: bumps the version itself)
        }
    }

private:
    std::vector<torch::Tensor> params_, m_, v_, step_;
    double lr_, b1_, b2_, eps_;
};

// torch::nn::utils::clip_grad_norm_ (L2) with multi-tensor kernels: returns
// the total norm before clipping (one device read).
inline double clip_grad_norm_fused(const std::vector<torch::Tensor>& params, double max_norm) {
    torch::NoGradGuard ng;
    std::vector<torch::Tensor> g;
    for (auto& p : params) if (p.grad().defined()) g.push_back(p.grad());
    if (g.empty()) return 0.0;
    auto total = torch::stack(at::_foreach_norm(g, 2)).norm(2);
    auto coef = torch::clamp(max_norm / (total + 1e-6), c10::nullopt, 1.0);
    at::_foreach_mul_(g, coef);
    return total.item<double>();
}

}  // namespace florent_rl
