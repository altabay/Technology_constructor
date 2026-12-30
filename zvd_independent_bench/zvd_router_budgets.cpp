// ============================================================================
// zvd_router_budgets.cpp
// Replays the "cognitive theatre" planner of 13.12_zvd_cognitive_duel.cpp on the same
// prompt bank (cognitive_prompts_1024.bin) and prints, for every request, how many
// generation steps ZVD would run for it.
//
// Same calls and arithmetic as plan_cognitive_swarm_chunk() in the duel (version of 30 Dec 2026):
//   theatre.arbitrate(prompt, gl_inv, 0.0) -> step budget {0, 12, 36, 72}
//   budget capped to 12 when verdict < 0, record_verification_feedback(branch, verdict >= 0)
//   cooperative triad redistribution (base cap 12) with step_autoregressive() early stop,
//   which now cuts the remainder to min(rem, 4 * checkpoint)
//   chunk of 64 agents runs round(mean(budget)) steps for every agent; no "captain window"
// The theatre header is used unchanged.
//
// Usage: zvd_router_budgets <cognitive_prompts_1024.bin> <requests> <agents> <variant>
//   variant: as_is      - prompts exactly as in the duel
//            space      - the same prompts with one trailing space added
//            no_hint    - the same prompts, but gl_inv (the dataset hint) set to 0
// Output (TSV): req_id bank_idx gl_inv verdict directive agent_budget triad_budget chunk_steps
// Each variant must run in its own process: the theatre keeps global state.
// ============================================================================
#include <algorithm>
#include <cstdlib>
#include <string>
#include <string_view>
#include "13.12_zvd_cognitive_theatre_v33.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Entry {
    int8_t gl_inv;
    std::string text;
};

bool load_bank(const char* path, std::vector<Entry>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0, count = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&count), 4);
    if (!f || magic != 0x5A564450u) return false;
    for (uint32_t i = 0; i < count; ++i) {
        int8_t gl = 0;
        uint8_t res = 0;
        uint16_t len = 0;
        f.read(reinterpret_cast<char*>(&gl), 1);
        f.read(reinterpret_cast<char*>(&res), 1);
        f.read(reinterpret_cast<char*>(&len), 2);
        std::string t(len, '\0');
        if (len) f.read(t.data(), len);
        if (!f) return false;
        out.push_back({gl, std::move(t)});
    }
    return !out.empty();
}

constexpr uint32_t kVeto = 0u, kFast = 12u, kDeep = 36u, kSearch = 72u, kTriadBaseCap = 12u;

// same mapping as compute_cognitive_step_budget() in the duel
uint32_t step_budget(const ArbitrationResult& a) {
    if (a.verdict < 0 || a.routing_directive == "THEATRE_Q16_ENTROPY_VETO") return kVeto;
    if (a.routing_directive == "THEATRE_FAST_CONCISE") return kFast;
    if (a.routing_directive == "THEATRE_DEEP_COT") return kDeep;
    return kSearch;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s cognitive_prompts_1024.bin requests agents as_is|space|no_hint\n", argv[0]);
        return 2;
    }
    std::vector<Entry> bank;
    if (!load_bank(argv[1], bank)) {
        std::fprintf(stderr, "cannot read prompt bank %s\n", argv[1]);
        return 1;
    }
    const uint32_t requests = static_cast<uint32_t>(std::atoi(argv[2]));
    const uint32_t agents = static_cast<uint32_t>(std::atoi(argv[3]));
    const std::string variant = argv[4];
    auto& theatre = ::get_thread_theatre();

    std::printf("req_id\tbank_idx\tgl_inv\tverdict\tdirective\tagent_budget\ttriad_budget\tchunk_steps\n");
    for (uint32_t c0 = 0; c0 < requests; c0 += agents) {
        const uint32_t n = std::min(agents, requests - c0);
        std::vector<uint32_t> budget(n), triad(n);
        std::vector<uint8_t> sector(n);
        std::vector<int> verdict(n);
        std::vector<std::string> directive(n);
        std::vector<int8_t> gl(n);
        for (uint32_t b = 0; b < n; ++b) {
            const uint32_t req = c0 + b;
            const Entry& e = bank[req % bank.size()];
            std::string text = e.text;
            int8_t g = e.gl_inv;
            if (variant == "space") text += " ";
            if (variant == "no_hint") g = 0;
            const ArbitrationResult r = theatre.arbitrate(text, g, 0.0);
            const bool ok = r.verdict >= 0;
            theatre.record_verification_feedback(r.branch_idx, ok);
            uint32_t bud = step_budget(r);
            if (!ok && bud > kFast) bud = kFast;
            budget[b] = bud;
            sector[b] = r.target_sector;
            verdict[b] = r.verdict;
            directive[b] = std::string(r.routing_directive);
            gl[b] = g;
        }
        // cooperative triad redistribution, as in plan_cognitive_swarm_chunk() (30 Dec)
        triad = budget;
        const uint32_t tracked = std::min<uint32_t>(n, 128u);
        for (uint32_t g = 0; g + 2 < tracked; g += 3) {
            uint32_t p1[3], rem[3];
            int heavy = 0;
            for (int k = 0; k < 3; ++k) {
                p1[k] = std::min<uint32_t>(budget[g + k], kTriadBaseCap);
                rem[k] = budget[g + k] > kTriadBaseCap ? budget[g + k] - kTriadBaseCap : 0u;
                heavy += rem[k] > 0;
            }
            for (int k = 0; k < 3; ++k) {
                if (!rem[k]) continue;
                if (heavy == 1) rem[k] = static_cast<uint32_t>((static_cast<uint64_t>(rem[k]) * 21846u) >> 16);
                else if (heavy == 2) rem[k] = static_cast<uint32_t>((static_cast<uint64_t>(rem[k] << 1u) * 21846u) >> 16);
                const int32_t sig = static_cast<int32_t>(rem[k] & 0x7Fu);
                for (uint32_t cp = 0; cp < 8; ++cp) {
                    if (theatre.step_autoregressive(cp << 3u, sig, sector[g + k]).early_stop) {
                        rem[k] = std::min<uint32_t>(rem[k], cp << 2u);
                        break;
                    }
                }
            }
            for (int k = 0; k < 3; ++k) triad[g + k] = p1[k] + rem[k];
        }
        uint64_t sum = 0;
        for (uint32_t b = 0; b < n; ++b) sum += triad[b];
        const uint32_t chunk_steps = static_cast<uint32_t>((sum + n / 2) / n);
        for (uint32_t b = 0; b < n; ++b)
            std::printf("%u\t%u\t%d\t%d\t%s\t%u\t%u\t%u\n", c0 + b, static_cast<uint32_t>((c0 + b) % bank.size()),
                        gl[b], verdict[b], directive[b].c_str(), budget[b], triad[b], chunk_steps);
    }
    return 0;
}
