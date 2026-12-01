// Checkpoint converter after new actor input channels were appended (the
// encoder's ACTOR_CH grew): every tensor is copied from the old checkpoint;
// each actor's 1x1 stem gets the old weights for the old channels and ZERO
// weights for the new ones, so the converted net decides exactly as before
// until training uses the new inputs. ch_scale (a fixed buffer) is the new
// default. A policy output layer with heads appended (HB_DSTEP) gets its old
// rows and zero new ones (destroy-first starts on "none"). Any other shape
// difference is an error.
//
//   widen_input OLD.pt NEW.pt
#include <iostream>
#include "../train/model.hpp"
using namespace florent_rl;

static int changed = 0;
static void load_rec(torch::nn::Module& m, torch::serialize::InputArchive& a, const std::string& path) {
    for (auto& kv : m.named_parameters(/*recurse=*/false)) {
        torch::Tensor old;
        a.read(kv.key(), old, /*is_buffer=*/false);
        torch::NoGradGuard ng;
        torch::Tensor& t = kv.value();
        if (old.sizes() == t.sizes()) { t.copy_(old); continue; }
        if (t.dim() == 4 && old.dim() == 4 && t.size(0) == old.size(0) && t.size(1) > old.size(1) && kv.key() == "weight") {
            t.zero_();
            t.narrow(1, 0, old.size(1)).copy_(old);
            std::cout << "  " << path << kv.key() << ": " << old.sizes() << " -> " << t.sizes() << " (new input channels: zero weights)\n";
            changed++;
            continue;
        }
        // critic hidden Linear: the new scalars (core HP per team) are the LAST
        // single features; zero columns go there, before the big / huge blocks
        if (t.dim() == 2 && old.dim() == 2 && t.size(0) == old.size(0) && t.size(1) > old.size(1)
            && kv.key() == "weight" && path.find("hidden") != std::string::npos) {
            const int64_t k = t.size(1) - old.size(1);
            const int64_t n_single = ScalarFeatures::make(critic_single_scale(), critic_big(), critic_huge()).single_idx.numel();
            const int64_t pos = int64_t(TRUNK_CH) * 9 + n_single - k;
            t.zero_();
            t.narrow(1, 0, pos).copy_(old.narrow(1, 0, pos));
            t.narrow(1, pos + k, old.size(1) - pos).copy_(old.narrow(1, pos, old.size(1) - pos));
            std::cout << "  " << path << kv.key() << ": " << old.sizes() << " -> " << t.sizes() << " (" << k << " zero columns at " << pos << ")\n";
            changed++;
            continue;
        }
        // a policy output layer with new heads appended (HB_DSTEP): old rows copied,
        // the new rows' weights zero; bias zero except the destroy-first head's
        // "none" option (+2: it starts rarely destroying)
        if (old.dim() == t.dim() && t.size(0) > old.size(0) && (t.dim() == 1 || t.size(1) == old.size(1))
            && path.size() >= 4 && path.compare(path.size() - 4, 4, "out.") == 0) {
            t.zero_();
            t.narrow(0, 0, old.size(0)).copy_(old);
            const int64_t k = t.size(0) - old.size(0);
            if (t.dim() == 1 && t.size(0) == policy_logit_count(P_BUILDER) && k == HEAD_SIZE[HB_DSTEP])
                t[head_offset(P_BUILDER, HB_DSTEP)] = 2.f;
            std::cout << "  " << path << kv.key() << ": " << old.sizes() << " -> " << t.sizes() << " (" << k << " new output rows)\n";
            changed++;
            continue;
        }
        std::cerr << "shape mismatch at " << path << kv.key() << ": " << old.sizes() << " vs " << t.sizes() << "\n";
        std::exit(3);
    }
    for (auto& kv : m.named_buffers(/*recurse=*/false)) {
        torch::Tensor old;
        a.read(kv.key(), old, /*is_buffer=*/true);
        torch::NoGradGuard ng;
        if (old.sizes() == kv.value().sizes()) kv.value().copy_(old);
        else std::cout << "  " << path << kv.key() << ": " << old.sizes() << " -> " << kv.value().sizes() << " (fixed buffer: new default)\n";
    }
    for (auto& kv : m.named_children()) {
        torch::serialize::InputArchive sub;
        a.read(kv.key(), sub);
        load_rec(*kv.value(), sub, path + kv.key() + ".");
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: widen_input OLD.pt NEW.pt\n"; return 2; }
    Teacher net;
    torch::serialize::InputArchive a;
    a.load_from(argv[1], torch::Device(torch::kCPU));
    load_rec(*net, a, "");
    std::cout << changed << " weight(s) widened (actor " << fe::ACTOR_CH << " ch, critic " << fe::CRITIC_CH << " ch)\n";
    torch::save(net, argv[2]);
    std::cout << "saved " << argv[2] << "\n";
}
