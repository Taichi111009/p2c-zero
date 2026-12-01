#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"

namespace p2c::arena {

struct XotOpening {
    std::string      line;   // e.g. "f5d6c3d3c4f4f6f3"
    Board            board{};
    int              ply = 0;
    std::vector<int> moves;
};

inline constexpr int parse_sq(char file_ch, char rank_ch) noexcept {
    char f = file_ch;
    if (f >= 'A' && f <= 'H') f = static_cast<char>(f - 'A' + 'a');
    if (f < 'a' || f > 'h' || rank_ch < '1' || rank_ch > '8') return -1;
    const int col = f - 'a';
    const int row = rank_ch - '1';
    return row * 8 + col;
}

inline std::string sq_to_str(int sq) {
    if (sq == MOVE_PASS) return "ps";
    if (sq < 0 || sq >= 64) return "--";
    char buf[3];
    buf[0] = static_cast<char>('a' + (sq & 7));
    buf[1] = static_cast<char>('1' + (sq >> 3));
    buf[2] = '\0';
    return std::string(buf);
}

inline bool replay_opening_line(const std::string& raw, XotOpening& out) {
    std::string clean;
    clean.reserve(raw.size());
    for (char ch : raw) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        clean.push_back(ch);
    }
    if (clean.empty() || (clean.size() & 1u) != 0u) return false;

    Board b = Board::initial();
    std::vector<int> seq;
    seq.reserve(clean.size() / 2u);
    int ply = 0;

    for (size_t i = 0; i < clean.size(); i += 2) {
        const uint64_t legal = bb::get_moves(b.P, b.O);
        if (legal == 0ULL) return false;
        const int sq = parse_sq(clean[i], clean[i + 1]);
        if (sq < 0 || sq >= 64 || !((legal >> sq) & 1ULL)) return false;
        const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
        b = apply_move(b, sq, fl);
        seq.push_back(sq);
        ++ply;
    }

    out.line  = std::move(clean);
    out.board = b;
    out.ply   = ply;
    out.moves = std::move(seq);
    return true;
}

// Generate `count` balanced, corner-free, D4-unique 8-ply XOT openings deterministically.
inline std::vector<XotOpening> generate_xot_openings(size_t count = 300,
                                                     uint64_t seed = 0x58072026ULL) {
    constexpr uint64_t kCornerMask = 0x8100000000000081ULL;
    std::vector<XotOpening> out;
    out.reserve(count);
    std::set<std::pair<uint64_t, uint64_t>> seen_canon;

    uint64_t st = seed ^ 0xA5A5F0F012345678ULL;
    auto rng = [&]() -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    auto canon_pair = [](uint64_t P, uint64_t O) -> std::pair<uint64_t, uint64_t> {
        std::pair<uint64_t, uint64_t> best{P, O};
        for (int sym = 1; sym < 8; ++sym) {
            const std::pair<uint64_t, uint64_t> cand{
                eval::transform_bb(P, sym),
                eval::transform_bb(O, sym)
            };
            if (cand < best) best = cand;
        }
        return best;
    };

    size_t attempts = 0;
    const size_t max_attempts = count * 200u + 10000u;
    while (out.size() < count && attempts < max_attempts) {
        ++attempts;
        Board b = Board::initial();
        std::string line;
        std::vector<int> seq;
        bool ok = true;

        for (int ply = 0; ply < 8; ++ply) {
            uint64_t m = bb::get_moves(b.P, b.O);
            if (m == 0ULL) {
                ok = false;
                break;
            }
            const int cnt = bb::popcount(m);
            int pick = static_cast<int>(rng() % static_cast<uint64_t>(cnt));
            for (int k = 0; k < pick; ++k) m &= (m - 1);
            const int sq = bb::ctz(m);
            const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
            b = apply_move(b, sq, fl);
            line += sq_to_str(sq);
            seq.push_back(sq);
        }
        if (!ok) continue;
        if (((b.P | b.O) & kCornerMask) != 0ULL) continue;

        const uint64_t mp = bb::get_moves(b.P, b.O);
        const uint64_t mo = bb::get_moves(b.O, b.P);
        if (mp == 0ULL || mo == 0ULL) continue;
        const int mob_diff = bb::popcount(mp) - bb::popcount(mo);
        if (mob_diff < -4 || mob_diff > 4) continue;

        const auto key = canon_pair(b.P, b.O);
        if (!seen_canon.insert(key).second) continue;

        out.push_back(XotOpening{std::move(line), b, 8, std::move(seq)});
    }
    return out;
}

inline bool save_xot_openings(const std::string& path, const std::vector<XotOpening>& list) {
    std::ofstream ofs(path);
    if (!ofs) return false;
    ofs << "# P2C-Zero XOT 8-ply openings (" << list.size() << " balanced positions)\n";
    for (const auto& op : list) {
        ofs << op.line << '\n';
    }
    return static_cast<bool>(ofs);
}

inline std::vector<XotOpening> load_xot_openings(const std::string& path) {
    std::vector<XotOpening> out;
    std::ifstream ifs(path);
    if (!ifs) return out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        // Trim trailing comments
        const auto pos = line.find('#');
        if (pos != std::string::npos) line.resize(pos);
        XotOpening op{};
        if (replay_opening_line(line, op)) {
            out.push_back(std::move(op));
        }
    }
    return out;
}

} // namespace p2c::arena
