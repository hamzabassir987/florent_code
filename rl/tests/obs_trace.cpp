// Replays a logged game (.game + .map26) and prints, for one unit id, its
// position, action and navigation / economy / clock inputs each round.
//   obs_trace GAME MAP ID [ROUNDS]
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include "../sim/florent_game.hpp"
#include "../sim/florent_heads.hpp"
using namespace florent_rl;
int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: obs_trace GAME MAP ID\n"; return 2; }
    std::ifstream f(argv[1]); std::string line, k; uint64_t seed = 0; int maxt = 200;
    std::map<int, std::map<int, std::vector<Candidate>>> acts;   // round -> id -> actions
    while (std::getline(f, line)) {
        std::istringstream is(line); is >> k;
        if (k == "seed") is >> seed;
        else if (k == "max_turns") is >> maxt;
        else if (k == "actions") break;
    }
    int r, id, kd, a, b, c, d;
    while (f >> r >> id >> kd >> a >> b >> c >> d) acts[r][id].push_back({ActionKind(kd), a, b, c, d});
    const int want = std::atoi(argv[3]);
    Match m; if (!m.load(argv[2], seed)) { std::cerr << "bad map\n"; return 3; }
    m.reset(); m.game.max_turns = maxt;
    while (!m.game.over) {
        for (int u : m.acting_units()) {
            if (u >= int(m.game.ents.size()) || !m.game.ents[u].alive) continue;
            const auto& e = m.game.ents[u];
            m.observe(u);
            if (e.id == want) {
                std::vector<float> o; m.encode_only(u, o);
                const float* s = o.data() + fe::ACTOR_SPATIAL;
                std::cout << "r" << m.game.round << " (" << e.x << "," << e.y << ") clk " << s[fe::S_CLOCK] << " r9 " << s[9] << " nav";
                for (int t = 0; t < fe::NAV_TARGETS; t++) {
                    std::cout << " [" << s[fe::S_NAV + 5 * t];
                    for (int j = 1; j < 5; j++) std::cout << (s[fe::S_NAV + 5 * t + j] ? "NESW"[j - 1] : '.');
                    std::cout << "]";
                }
                std::cout << " econ " << s[fe::S_ECON] << "/" << s[fe::S_ECON + 1] << "/" << s[fe::S_ECON + 2] << " ti " << m.game.teams[e.team].ti << " price conv/harv/spike " << s[fe::ACTOR_COSTS] << "/" << s[fe::ACTOR_COSTS + 2] << "/" << s[fe::ACTOR_COSTS + 7] << " act";
                for (auto& cd : acts[m.game.round][e.id]) std::cout << " " << int(cd.kind) << ":" << cd.a << "," << cd.b << "," << cd.c;
                std::cout << "\n";
                if (std::getenv("PROBE")) {   // the 4 adjacent tiles: route state, plan, conveyor legality
                    const float* sp = o.data();
                    const int P2 = fe::PATCH * fe::PATCH, c0 = fe::HALF * fe::PATCH + fe::HALF;
                    int8_t plan4[4]; plan4_from_obs(o.data(), plan4);
                    int broken = 0; for (int i = 0; i < P2; i++) broken += sp[fe::C_ROUTE * P2 + i] == 3;
                    std::cout << "    has_choice " << has_choice(m.game, u, plan4) << " moves";
                    for (int d = 0; d <= 8; d++) std::cout << (m.game.can_move(u, d) == fe::OK ? "1" : "0");
                    std::cout << " mcd " << e.mcd << " acd " << e.acd;
                    std::cout << "    broken route cells in patch " << broken;
                    for (int i = 0; i < 4; i++) {
                        const int d = CARD4[i], x = e.x + fe::DX[d], y = e.y + fe::DY[d];
                        const int cell = c0 + fe::DY[d] * fe::PATCH + fe::DX[d];
                        int legal = 0, endok = 0, can = 0;
                        for (int dd = 1; dd <= 8; dd++) {
                            const bool cb = m.game.inb(x, y) && m.game.can_build(u, fe::CONVEYOR, x, y, dd) == fe::OK;
                            const bool eo = m.game.inb(x, y) && conveyor_end_ok(m.game, u, x, y, dd);
                            can += cb; endok += cb && eo; legal += cb && eo && (plan4[i] == 0 || plan4[i] == dd);
                        }
                        std::cout << "  " << "NESW"[i] << ":route " << sp[fe::C_ROUTE * P2 + cell] << " plan " << int(plan4[i]) << " can " << can << " end_ok " << endok << " legal " << legal;
                    }
                    std::cout << "\n";
                }
            }
            for (auto& cd : acts[m.game.round][e.id]) m.act(u, cd);
        }
        m.game.end_round();
    }
    std::cout << "winner " << m.game.winner << " ti " << m.game.teams[0].ti_collected << "/" << m.game.teams[1].ti_collected << "\n";
}
