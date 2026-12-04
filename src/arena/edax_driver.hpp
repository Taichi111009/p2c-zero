#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "arena/sprt.hpp"
#include "arena/xot.hpp"
#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "search/mpc.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

namespace p2c::arena {

// Persistent Edax 4.6/4.7 subprocess communicating via numbered GTP over POSIX pipes.
class EdaxProcess {
public:
    EdaxProcess() = default;
    ~EdaxProcess() { close(); }

    EdaxProcess(const EdaxProcess&) = delete;
    EdaxProcess& operator=(const EdaxProcess&) = delete;

    static bool is_available(const std::string& bin_path) noexcept {
        return !bin_path.empty() && ::access(bin_path.c_str(), X_OK) == 0;
    }

    static std::string resolve_eval_file(const std::string& bin_path) {
        const auto slash = bin_path.rfind('/');
        const std::string dir = (slash != std::string::npos) ? bin_path.substr(0, slash) : ".";
        const std::string c1 = dir + "/data/eval.dat";
        if (::access(c1.c_str(), R_OK) == 0) return c1;
        const std::string c2 = dir + "/eval.dat";
        if (::access(c2.c_str(), R_OK) == 0) return c2;
        return "";
    }

    bool start(const std::string& bin_path, int level, int threads_per_proc = 1,
               const std::string& eval_file_override = "") {
        close();
        if (!is_available(bin_path)) return false;

        int p_in[2]{-1, -1};
        int p_out[2]{-1, -1};
        if (::pipe(p_in) != 0 || ::pipe(p_out) != 0) {
            if (p_in[0] >= 0) { ::close(p_in[0]); ::close(p_in[1]); }
            if (p_out[0] >= 0) { ::close(p_out[0]); ::close(p_out[1]); }
            return false;
        }

        const std::string eval_file = eval_file_override.empty()
                                          ? resolve_eval_file(bin_path)
                                          : eval_file_override;

        const pid_t pid = ::fork();
        if (pid < 0) {
            ::close(p_in[0]); ::close(p_in[1]);
            ::close(p_out[0]); ::close(p_out[1]);
            return false;
        }

        if (pid == 0) {
            ::dup2(p_in[0], STDIN_FILENO);
            ::dup2(p_out[1], STDOUT_FILENO);
            int dn = ::open("/dev/null", O_WRONLY);
            if (dn >= 0) {
                ::dup2(dn, STDERR_FILENO);
                ::close(dn);
            }
            ::close(p_in[0]); ::close(p_in[1]);
            ::close(p_out[0]); ::close(p_out[1]);

            std::vector<std::string> args;
            args.push_back(bin_path);
            args.push_back("-gtp");
            if (!eval_file.empty()) {
                args.push_back("-eval-file");
                args.push_back(eval_file);
            }
            args.push_back("-l");
            args.push_back(std::to_string(std::clamp(level, 1, 60)));
            args.push_back("-book-usage");
            args.push_back("off");
            args.push_back("-n");
            args.push_back(std::to_string(std::max(1, threads_per_proc)));

            std::vector<char*> argv;
            argv.reserve(args.size() + 1u);
            for (auto& s : args) argv.push_back(s.data());
            argv.push_back(nullptr);

            ::execvp(bin_path.c_str(), argv.data());
            ::_exit(127);
        }

        ::close(p_in[0]);
        ::close(p_out[1]);
        pid_    = pid;
        fd_in_  = p_in[1];
        fd_out_ = p_out[0];
        cmd_id_ = 1;

        std::string resp;
        if (!send_command("name", resp)) {
            close();
            return false;
        }
        return true;
    }

    void close() noexcept {
        if (fd_in_ >= 0) {
            std::string dummy;
            (void)send_command("quit", dummy);
            ::close(fd_in_);
            fd_in_ = -1;
        }
        if (fd_out_ >= 0) {
            ::close(fd_out_);
            fd_out_ = -1;
        }
        if (pid_ > 0) {
            int status = 0;
            ::waitpid(pid_, &status, 0);
            pid_ = -1;
        }
        rx_buf_.clear();
    }

    bool clear_board() {
        std::string resp;
        return send_command("clear_board", resp);
    }

    bool play_move(bool is_black, int sq) {
        const std::string mv_str = (sq == MOVE_PASS) ? std::string("pass") : sq_to_str(sq);
        const std::string cmd = std::string("play ") + (is_black ? "black " : "white ") + mv_str;
        std::string resp;
        return send_command(cmd, resp);
    }

    // Returns legal square [0..63] or MOVE_PASS on pass, -1 on protocol error.
    int genmove(bool is_black) {
        const std::string cmd = std::string("genmove ") + (is_black ? "black" : "white");
        std::string resp;
        if (!send_command(cmd, resp)) return -1;

        // Trim whitespace
        while (!resp.empty() && (resp.back() == ' ' || resp.back() == '\r' || resp.back() == '\n' || resp.back() == '\t')) {
            resp.pop_back();
        }
        size_t pos = 0;
        while (pos < resp.size() && (resp[pos] == ' ' || resp[pos] == '\t')) ++pos;
        std::string tok = resp.substr(pos);
        for (char& ch : tok) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (tok == "pass" || tok == "ps") return MOVE_PASS;
        if (tok.size() >= 2) {
            return parse_sq(tok[0], tok[1]);
        }
        return -1;
    }

private:
    bool send_command(const std::string& cmd, std::string& out_payload) {
        if (fd_in_ < 0 || fd_out_ < 0) return false;
        const int id = cmd_id_++;
        const std::string line = std::to_string(id) + " " + cmd + "\n";

        size_t written = 0;
        while (written < line.size()) {
            const ssize_t n = ::write(fd_in_, line.data() + written, line.size() - written);
            if (n <= 0) return false;
            written += static_cast<size_t>(n);
        }

        // Read until GTP blank line "\n\n"
        while (true) {
            const size_t dbl = rx_buf_.find("\n\n");
            if (dbl != std::string::npos) {
                std::string block = rx_buf_.substr(0, dbl);
                rx_buf_.erase(0, dbl + 2);
                if (block.empty()) continue;
                const char kind = block[0];
                if (kind != '=') return false;
                // Parse optional "= <id> <payload>"
                std::istringstream iss(block.substr(1));
                int resp_id = -1;
                if (!(iss >> resp_id) || resp_id != id) return false;
                std::getline(iss, out_payload);
                return true;
            }
            char tmp[512];
            const ssize_t r = ::read(fd_out_, tmp, sizeof(tmp));
            if (r <= 0) return false;
            rx_buf_.append(tmp, static_cast<size_t>(r));
        }
    }

    pid_t pid_   = -1;
    int fd_in_   = -1;
    int fd_out_  = -1;
    int cmd_id_  = 1;
    std::string rx_buf_;
};

struct EdaxBenchConfig {
    std::string edax_bin;
    std::string eval_file;
    int         edax_level          = 1;
    int         num_pairs           = 100; // 100 pairs = 200 games
    int         engine_depth        = 4;
    int         engine_time_ms      = 0;
    int         endgame_empties        = 12;
    int         endgame_wld_empties    = 0;
    int         endgame_mpc_empties    = 0;
    float       endgame_mpc_t          = 1.85f;
    int         endgame_mpc_leaf_exact = 16;
    int         num_threads            = 4;
    size_t      tt_mb               = 32;
    bool        mpc_enabled         = false;
    float       mpc_t_base          = 1.55f;
    bool        multi_stage_mpc     = false;
    bool        static_mpc          = false;
    std::shared_ptr<const eval::EndgameMoEval> mo_eval;
    std::string log_csv;
    uint32_t    gen_id              = 0;
    std::string model_name          = "model";
};

struct EdaxBenchResult {
    bool               available       = false;
    int                games           = 0;
    int                wins            = 0;
    int                draws           = 0;
    int                losses          = 0;
    int                protocol_errors = 0;
    int                pass_syncs      = 0;
    std::array<int, 5> penta{};
    double             win_rate        = 0.5;
    double             avg_disc_diff   = 0.0;
    double             elo             = 0.0;
    double             elo_ci95        = 0.0;
    double             elapsed_sec     = 0.0;
};

template <typename Eval>
inline int play_single_edax_game(search::SearchEngine<Eval>& engine,
                                 EdaxProcess& edax,
                                 const XotOpening& op,
                                 bool engine_is_black,
                                 const search::SearchConfig& scfg,
                                 bool& ok,
                                 int& pass_count) {
    ok = true;
    pass_count = 0;
    if (!edax.clear_board()) { ok = false; return 0; }
    for (size_t i = 0; i < op.moves.size(); ++i) {
        const bool mv_is_black = ((i & 1u) == 0u);
        if (!edax.play_move(mv_is_black, op.moves[i])) { ok = false; return 0; }
    }

    Board b = op.board;
    int ply = op.ply;
    bool stm_is_black = ((ply & 1) == 0);
    int consec_pass = 0;

    while (b.empties() > 0 && consec_pass < 2) {
        const uint64_t m = bb::get_moves(b.P, b.O);
        if (m == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) break;
            if (stm_is_black == engine_is_black) {
                if (!edax.play_move(stm_is_black, MOVE_PASS)) { ok = false; break; }
            } else {
                const int emv = edax.genmove(stm_is_black);
                if (emv != MOVE_PASS) { ok = false; break; }
            }
            ++pass_count;
            b = apply_pass(b);
            stm_is_black = !stm_is_black;
            ++consec_pass;
            continue;
        }
        consec_pass = 0;

        int sq = MOVE_NONE;
        if (stm_is_black == engine_is_black) {
            const auto r = engine.search(b.P, b.O, ply, scfg);
            sq = r.best_move;
            if (sq < 0 || sq >= 64 || !((m >> sq) & 1ULL)) sq = bb::ctz(m);
            if (!edax.play_move(stm_is_black, sq)) { ok = false; break; }
        } else {
            sq = edax.genmove(stm_is_black);
            if (sq < 0 || sq >= 64 || !((m >> sq) & 1ULL)) {
                ok = false;
                sq = bb::ctz(m);
            }
        }

        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        stm_is_black = !stm_is_black;
        ++ply;
    }

    const int stm_diff = final_disc_diff(b.P, b.O);
    return (stm_is_black == engine_is_black) ? stm_diff : -stm_diff;
}

template <typename Eval>
inline EdaxBenchResult run_edax_benchmark(const Eval& base_eval,
                                          const search::MpcTable* mpc,
                                          const std::vector<XotOpening>& openings,
                                          const EdaxBenchConfig& cfg) {
    EdaxBenchResult out{};
    if (openings.empty() || !EdaxProcess::is_available(cfg.edax_bin)) {
        return out;
    }

    const int nthreads = std::max(1, std::min(cfg.num_threads, cfg.num_pairs));
    std::atomic<int> next_pair{0};
    std::mutex sprt_mtx;
    PentanomialSprt agg(SprtConfig{0.0, 15.0, 0.05, 0.05, cfg.num_pairs * 2});
    std::atomic<bool> start_ok{true};
    std::atomic<int>  proto_errs{0};
    std::atomic<int>  pass_sum{0};

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthreads));

    for (int tid = 0; tid < nthreads; ++tid) {
        workers.emplace_back([&, tid]() {
            (void)tid;
            EdaxProcess edax;
            if (!edax.start(cfg.edax_bin, cfg.edax_level, 1, cfg.eval_file)) {
                start_ok.store(false, std::memory_order_relaxed);
                return;
            }
            search::TranspositionTable tt(cfg.tt_mb);
            search::SearchEngine<Eval> engine(tt, mpc, base_eval);
            engine.set_endgame_mo(cfg.mo_eval);
            search::SearchConfig scfg{};
            scfg.max_depth             = cfg.engine_depth;
            scfg.time_limit_ms         = cfg.engine_time_ms;
            scfg.endgame_exact_empties  = cfg.endgame_empties;
            scfg.endgame_wld_empties    = cfg.endgame_wld_empties;
            scfg.endgame_mpc_empties    = cfg.endgame_mpc_empties;
            scfg.endgame_mpc_t          = cfg.endgame_mpc_t;
            scfg.endgame_mpc_leaf_exact = cfg.endgame_mpc_leaf_exact;
            scfg.num_threads            = 1;
            scfg.mpc_enabled           = cfg.mpc_enabled && (mpc != nullptr);
            scfg.mpc_t_base            = cfg.mpc_t_base;
            scfg.multi_stage_mpc       = cfg.multi_stage_mpc;
            scfg.static_mpc            = cfg.static_mpc;

            while (true) {
                const int pid = next_pair.fetch_add(1, std::memory_order_relaxed);
                if (pid >= cfg.num_pairs) break;
                const XotOpening& op = openings[static_cast<size_t>(pid) % openings.size()];
                bool ok1 = true, ok2 = true;
                int p1 = 0, p2 = 0;
                tt.clear();
                const int d_black = play_single_edax_game(engine, edax, op, true, scfg, ok1, p1);
                tt.clear();
                const int d_white = play_single_edax_game(engine, edax, op, false, scfg, ok2, p2);
                if (!ok1) proto_errs.fetch_add(1, std::memory_order_relaxed);
                if (!ok2) proto_errs.fetch_add(1, std::memory_order_relaxed);
                pass_sum.fetch_add(p1 + p2, std::memory_order_relaxed);

                std::lock_guard<std::mutex> lk(sprt_mtx);
                agg.record_pair(d_black, d_white);
            }
        });
    }
    for (auto& th : workers) th.join();
    const auto t1 = std::chrono::steady_clock::now();

    if (!start_ok.load(std::memory_order_relaxed) && agg.total_games() == 0) {
        return out;
    }

    out.available       = true;
    out.games           = agg.total_games();
    out.wins            = agg.wins();
    out.draws           = agg.draws();
    out.losses          = agg.losses();
    out.protocol_errors = proto_errs.load(std::memory_order_relaxed);
    out.pass_syncs      = pass_sum.load(std::memory_order_relaxed);
    out.penta           = agg.pentanomial();
    out.win_rate      = agg.mean_score();
    out.avg_disc_diff = agg.avg_disc_diff();
    out.elo           = agg.elo();
    out.elo_ci95      = agg.elo_ci95();
    out.elapsed_sec   = std::chrono::duration<double>(t1 - t0).count();

    if (!cfg.log_csv.empty()) {
        bool need_header = false;
        {
            std::ifstream check(cfg.log_csv);
            need_header = !check.good() || (check.peek() == std::ifstream::traits_type::eof());
        }
        std::ofstream ofs(cfg.log_csv, std::ios::app);
        if (ofs) {
            if (need_header) {
                ofs << "gen_id,model,edax_level,games,wins,draws,losses,win_rate,avg_disc_diff,elo,elo_ci95,elapsed_sec\n";
            }
            ofs << cfg.gen_id << ',' << cfg.model_name << ',' << cfg.edax_level << ','
                << out.games << ',' << out.wins << ',' << out.draws << ',' << out.losses << ','
                << out.win_rate << ',' << out.avg_disc_diff << ',' << out.elo << ','
                << out.elo_ci95 << ',' << out.elapsed_sec << '\n';
        }
    }
    return out;
}

} // namespace p2c::arena
