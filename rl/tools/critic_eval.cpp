// The critic's value of given board states (critic inputs from rl/tools/replay_critic.py).
//
//   critic_eval MODEL.pt ROWS.bin
//
// ROWS.bin: int32 n, then per row CRITIC_SPATIAL uint8 (board one-hots) and
// CRITIC_SCALARS int32 (fe::encode_critic layout). Prints one value per row
// (team-0 frame: positive = team A ahead).
#include <torch/torch.h>

#include <cstdio>
#include <fstream>
#include <iostream>

#include "model.hpp"

using namespace florent_rl;

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: critic_eval MODEL.pt ROWS.bin\n"; return 2; }
    Teacher net; torch::load(net, argv[1], torch::Device(torch::kCPU)); net->eval();
    std::ifstream f(argv[2], std::ios::binary);
    int32_t n = 0; f.read(reinterpret_cast<char*>(&n), 4);
    std::vector<uint8_t> sp(size_t(n) * fe::CRITIC_SPATIAL); std::vector<int32_t> sc(size_t(n) * fe::CRITIC_SCALARS);
    for (int i = 0; i < n; i++) {
        f.read(reinterpret_cast<char*>(sp.data() + size_t(i) * fe::CRITIC_SPATIAL), fe::CRITIC_SPATIAL);
        f.read(reinterpret_cast<char*>(sc.data() + size_t(i) * fe::CRITIC_SCALARS), 4 * fe::CRITIC_SCALARS);
    }
    if (!f) { std::cerr << "short file\n"; return 3; }
    torch::NoGradGuard ng;
    for (int s = 0; s < n; s += 256) {
        const int k = std::min(256, n - s);
        auto spt = torch::from_blob(sp.data() + size_t(s) * fe::CRITIC_SPATIAL, {k, fe::CRITIC_SPATIAL}, torch::kUInt8);
        auto sct = torch::from_blob(sc.data() + size_t(s) * fe::CRITIC_SCALARS, {k, fe::CRITIC_SCALARS}, torch::kInt32);
        auto v = net->value_split(spt, sct).contiguous();
        for (int i = 0; i < k; i++) std::printf("%.5f\n", v.data_ptr<float>()[i]);
    }
}
