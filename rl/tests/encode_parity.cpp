// encode_actor_fast (trainer path) vs encode_actor + clamp, and
// round_critic_packed vs packing encode_critic, on replayed logged games.
//   encode_parity GAME MAP [GAME MAP ...]
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include "../sim/florent_game.hpp"
using namespace florent_rl;
static long run(const char* gf, const char* mf, long& units) {
    std::ifstream f(gf); std::string line, k; uint64_t seed = 0; int maxt = 200;
    std::map<int, std::map<int, std::vector<Candidate>>> acts;
    while (std::getline(f, line)) { std::istringstream is(line); is >> k; if (k == "seed") is >> seed; else if (k == "max_turns") is >> maxt; else if (k == "actions") break; }
    int r, id, kd, a, b, c, d;
    while (f >> r >> id >> kd >> a >> b >> c >> d) acts[r][id].push_back({ActionKind(kd), a, b, c, d});
    Match m; if (!m.load(mf, seed)) return -1;
    m.reset(); m.game.max_turns = maxt;
    long bad = 0;
    std::vector<uint8_t> sp(fe::ACTOR_SPATIAL); std::vector<int32_t> sc(fe::ACTOR_SCALARS);
    while (!m.game.over) {
        {   // critic
            std::vector<uint32_t> pk; m.round_critic_packed(pk);
            std::vector<int32_t> ch, cs; fe::encode_critic(m.game, ch, cs);
            std::vector<uint32_t> ref; for (size_t i = 0; i < ch.size(); i++) { uint8_t v = uint8_t(ch[i]); if (v) ref.push_back(uint32_t(i) << 8 | v); }
            if (ref != pk) { bad++; std::cerr << "critic diff round " << m.game.round << "\n"; }
        }
        for (int u : m.acting_units()) {
            if (u >= int(m.game.ents.size()) || !m.game.ents[u].alive) continue;
            const auto& e = m.game.ents[u];
            m.observe(u);
            if (policy_of_type(e.type) >= 0) {
                auto& mem = m.memories.at(u);
                std::vector<int32_t> ch, s2; fe::encode_actor(m.game, mem, u, ch, s2);
                fe::encode_actor_fast(m.game, mem, u, sp.data(), sc.data());
                bool ok = std::memcmp(sc.data(), s2.data(), sc.size() * 4) == 0;
                for (int i = 0; ok && i < fe::ACTOR_SPATIAL; i++) ok = sp[i] == uint8_t(ch[i] < 0 ? 0 : ch[i] > 255 ? 255 : ch[i]);
                if (!ok) { bad++; if (bad < 5) std::cerr << "actor diff round " << m.game.round << " unit " << e.id << "\n"; }
                units++;
            }
            for (auto& cd : acts[m.game.round][e.id]) m.act(u, cd);
        }
        m.game.end_round();
    }
    return bad;
}
int main(int argc, char** argv) {
    long bad = 0, units = 0;
    for (int i = 1; i + 1 < argc; i += 2) { long b = run(argv[i], argv[i + 1], units); if (b < 0) { std::cerr << "bad map\n"; return 3; } bad += b; }
    std::cout << (bad ? "ENCODE PARITY FAILED " : "ENCODE PARITY OK ") << units << " unit encodings, " << bad << " mismatches\n";
    return bad ? 1 : 0;
}
