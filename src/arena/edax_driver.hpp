#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <poll.h>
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

    static std::string resolve_book_file(const std::string& bin_path) {
        const auto slash = bin_path.rfind('/');
        const std::string dir = (slash != std::string::npos) ? bin_path.substr(0, slash) : ".";
        const std::string c1 = dir + "/data/book.dat";
        if (::access(c1.c_str(), R_OK) == 0) return c1;
        const std::string c2 = dir + "/book.dat";
        if (::access(c2.c_str(), R_OK) == 0) return c2;
        return "";
    }

    static std::string ms_to_sec_str(int ms) {
        const int m = std::max(0, ms);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%d.%03d", m / 1000, m % 1000);
        return std::string(buf);
    }

    bool start(const std::string& bin_path, int level, int threads_per_proc = 1,
               const std::string& eval_file_override = "",
               int move_time_ms = 0, int game_time_ms = 0) {
        close();
        if (!is_available(bin_path)) return false;

        static std::once_flag sigpipe_once;
        std::call_once(sigpipe_once, []() { ::signal(SIGPIPE, SIG_IGN); });

        auto make_cloexec_pipe = [](int fds[2]) noexcept -> bool {
#ifdef __linux__
            return ::pipe2(fds, O_CLOEXEC) == 0;
#else
            if (::pipe(fds) != 0) return false;
            if (::fcntl(fds[0], F_SETFD, FD_CLOEXEC) != 0 ||
                ::fcntl(fds[1], F_SETFD, FD_CLOEXEC) != 0) {
                ::close(fds[0]);
                ::close(fds[1]);
                fds[0] = fds[1] = -1;
                return false;
            }
            return true;
#endif
        };

        int p_in[2]{-1, -1};
        int p_out[2]{-1, -1};
        if (!make_cloexec_pipe(p_in) || !make_cloexec_pipe(p_out)) {
            if (p_in[0] >= 0) { ::close(p_in[0]); ::close(p_in[1]); }
            if (p_out[0] >= 0) { ::close(p_out[0]); ::close(p_out[1]); }
            return false;
        }

        const std::string eval_file = eval_file_override.empty()
                                          ? resolve_eval_file(bin_path)
                                          : eval_file_override;
        const std::string book_file = resolve_book_file(bin_path);

        // Build argv completely before fork() so child only calls async-signal-safe syscalls.
        std::vector<std::string> args;
        args.push_back(bin_path);
        args.push_back("-gtp");
        if (!eval_file.empty()) {
            args.push_back("-eval-file");
            args.push_back(eval_file);
        }
        if (!book_file.empty()) {
            args.push_back("-book-file");
            args.push_back(book_file);
        }
        args.push_back("-book-usage");
        args.push_back("off");
        args.push_back("-ponder");
        args.push_back("off");
        args.push_back("-n");
        args.push_back(std::to_string(std::max(1, threads_per_proc)));
        // Pass -l before -move-time / -t because -l resets Edax play_type to fixed-level.
        args.push_back("-l");
        args.push_back(std::to_string(std::clamp(level, 1, 60)));
        if (move_time_ms > 0) {
            args.push_back("-move-time");
            args.push_back(ms_to_sec_str(std::max(1000, move_time_ms)));
        } else if (game_time_ms > 0) {
            args.push_back("-t");
            args.push_back(ms_to_sec_str(std::max(1000, game_time_ms)));
        }

        std::vector<char*> argv;
        argv.reserve(args.size() + 1u);
        for (auto& s : args) argv.push_back(s.data());
        argv.push_back(nullptr);
        const char* exec_path = bin_path.c_str();
        char* const* exec_argv = argv.data();

        const pid_t pid = ::fork();
        if (pid < 0) {
            ::close(p_in[0]); ::close(p_in[1]);
            ::close(p_out[0]); ::close(p_out[1]);
            return false;
        }

        if (pid == 0) {
            if (p_in[0] == STDIN_FILENO) {
                ::fcntl(STDIN_FILENO, F_SETFD, 0);
            } else {
                ::dup2(p_in[0], STDIN_FILENO);
                ::close(p_in[0]);
            }
            if (p_in[1] != STDIN_FILENO) ::close(p_in[1]);

            if (p_out[1] == STDOUT_FILENO) {
                ::fcntl(STDOUT_FILENO, F_SETFD, 0);
            } else {
                ::dup2(p_out[1], STDOUT_FILENO);
                ::close(p_out[1]);
            }
            if (p_out[0] != STDOUT_FILENO) ::close(p_out[0]);

            int dn = ::open("/dev/null", O_WRONLY | O_CLOEXEC);
            if (dn >= 0) {
                if (dn == STDERR_FILENO) {
                    ::fcntl(STDERR_FILENO, F_SETFD, 0);
                } else {
                    ::dup2(dn, STDERR_FILENO);
                    ::close(dn);
                }
            }

            ::signal(SIGPIPE, SIG_DFL);
            ::execvp(exec_path, exec_argv);
            ::_exit(127);
        }

        ::close(p_in[0]);
        ::close(p_out[1]);
        pid_    = pid;
        fd_in_  = p_in[1];
        fd_out_ = p_out[0];
        cmd_id_ = 1;

        std::string resp;
        if (!send_command("name", resp, 10000)) {
            close();
            return false;
        }
        return true;
    }

    bool is_running() const noexcept { return pid_ > 0 && fd_in_ >= 0 && fd_out_ >= 0; }

    void close() noexcept {
        try {
            if (fd_in_ >= 0) {
                std::string dummy;
                (void)send_command("quit", dummy, 500);
                ::close(fd_in_);
                fd_in_ = -1;
            }
            if (fd_out_ >= 0) {
                ::close(fd_out_);
                fd_out_ = -1;
            }
            if (pid_ > 0) {
                int status = 0;
                bool reaped = false;
                for (int i = 0; i < 30; ++i) {
                    const pid_t w = ::waitpid(pid_, &status, WNOHANG);
                    if (w == pid_ || (w < 0 && errno != EINTR)) {
                        reaped = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                if (!reaped) {
                    ::kill(pid_, SIGTERM);
                    for (int i = 0; i < 20; ++i) {
                        const pid_t w = ::waitpid(pid_, &status, WNOHANG);
                        if (w == pid_ || (w < 0 && errno != EINTR)) {
                            reaped = true;
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                }
                if (!reaped) {
                    ::kill(pid_, SIGKILL);
                    while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
                }
                pid_ = -1;
            }
            rx_buf_.clear();
        } catch (...) {
            if (fd_in_ >= 0) { ::close(fd_in_); fd_in_ = -1; }
            if (fd_out_ >= 0) { ::close(fd_out_); fd_out_ = -1; }
            if (pid_ > 0) {
                int status = 0;
                ::kill(pid_, SIGKILL);
                while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
                pid_ = -1;
            }
        }
    }

    bool clear_board() {
        std::string resp;
        return send_command("clear_board", resp);
    }

    bool set_time_settings(int main_sec, int byo_sec = 0, int byo_stones = 0) {
        const std::string cmd = "time_settings " + std::to_string(std::max(0, main_sec))
                              + " " + std::to_string(std::max(0, byo_sec))
                              + " " + std::to_string(std::max(0, byo_stones));
        std::string resp;
        return send_command(cmd, resp);
    }

    bool set_time_left(bool is_black, double sec, int stones = 0) {
        const int ms = std::max(0, static_cast<int>(std::lround(sec * 1000.0)));
        const std::string cmd = std::string("time_left ") + (is_black ? "black " : "white ")
                              + ms_to_sec_str(ms) + " " + std::to_string(std::max(0, stones));
        std::string resp;
        return send_command(cmd, resp);
    }

    bool play_move(bool is_black, int sq) {
        const std::string mv_str = (sq == MOVE_PASS) ? std::string("pass") : sq_to_str(sq);
        const std::string cmd = std::string("play ") + (is_black ? "black " : "white ") + mv_str;
        std::string resp;
        return send_command(cmd, resp);
    }

    // Returns legal square [0..63] or MOVE_PASS on pass, -1 on protocol error.
    int genmove(bool is_black, int timeout_ms = 120000) {
        const std::string cmd = std::string("genmove ") + (is_black ? "black" : "white");
        std::string resp;
        if (!send_command(cmd, resp, timeout_ms)) return -1;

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

    static bool parse_gtp_response_block(const std::string& raw_block,
                                         int expected_id,
                                         std::string& out_payload,
                                         bool* out_found_gtp = nullptr) {
        if (out_found_gtp != nullptr) *out_found_gtp = false;
        std::string block;
        block.reserve(raw_block.size());
        for (char ch : raw_block) {
            if (ch != '\r') block.push_back(ch);
        }
        size_t pos = 0;
        size_t gtp_pos = std::string::npos;
        while (pos < block.size()) {
            if (block[pos] == '=' || block[pos] == '?') {
                const bool has_next = (pos + 1 < block.size());
                const char nc = has_next ? block[pos + 1] : '\0';
                if (!has_next || nc == ' ' || nc == '\t' || nc == '\n' || (nc >= '0' && nc <= '9')) {
                    gtp_pos = pos;
                    break;
                }
            }
            const size_t nl = block.find('\n', pos);
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        if (gtp_pos == std::string::npos) return false;
        if (out_found_gtp != nullptr) *out_found_gtp = true;
        if (block[gtp_pos] != '=') return false;
        const size_t line_end = block.find('\n', gtp_pos);
        const std::string gtp_line = (line_end == std::string::npos)
            ? block.substr(gtp_pos + 1)
            : block.substr(gtp_pos + 1, line_end - (gtp_pos + 1));
        std::istringstream iss(gtp_line);
        int resp_id = -1;
        if (!(iss >> resp_id) || resp_id != expected_id) return false;
        std::getline(iss, out_payload);
        return true;
    }

private:
    bool send_command(const std::string& cmd, std::string& out_payload, int timeout_ms = 60000) {
        if (fd_in_ < 0 || fd_out_ < 0) return false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        auto remaining_ms = [&]() -> int {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now()).count();
            return (ms <= 0) ? 0 : static_cast<int>(std::min<long long>(ms, 2147483647LL));
        };
        auto wait_fd = [&](int fd, short events) -> bool {
            while (true) {
                const int rem = remaining_ms();
                if (rem <= 0) return false;
                struct pollfd pfd{};
                pfd.fd = fd;
                pfd.events = events;
                const int pr = ::poll(&pfd, 1, rem);
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (pr == 0) return false;
                if ((events & POLLOUT) && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
                if ((events & POLLIN) && !(pfd.revents & POLLIN) && (pfd.revents & (POLLERR | POLLNVAL))) return false;
                return true;
            }
        };

        const int id = cmd_id_++;
        const std::string line = std::to_string(id) + " " + cmd + "\n";

        size_t written = 0;
        while (written < line.size()) {
            if (!wait_fd(fd_in_, POLLOUT)) return false;
            const ssize_t n = ::write(fd_in_, line.data() + written, line.size() - written);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            written += static_cast<size_t>(n);
        }

        // Read until GTP blank line "\n\n"
        while (true) {
            const size_t dbl = rx_buf_.find("\n\n");
            if (dbl != std::string::npos) {
                std::string block = rx_buf_.substr(0, dbl);
                rx_buf_.erase(0, dbl + 2);
                if (block.empty()) continue;

                // Edax 4.7 can emit stdout diagnostics (e.g. "*** SEARCH STILL RUNNING ? (0) ***")
                // ahead of the "= <id> ..." GTP response line.
                bool found_gtp = false;
                const bool ok_resp = parse_gtp_response_block(block, id, out_payload, &found_gtp);
                if (!found_gtp) continue;
                return ok_resp;
            }
            if (!wait_fd(fd_out_, POLLIN)) return false;
            char tmp[512];
            const ssize_t r = ::read(fd_out_, tmp, sizeof(tmp));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            for (ssize_t i = 0; i < r; ++i) {
                if (tmp[i] != '\r') rx_buf_.push_back(tmp[i]);
            }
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
    int         engine_game_time_ms = 0;
    int         edax_move_time_ms   = 0;
    int         edax_game_time_ms   = 0;
    int         endgame_empties        = 12;
    int         endgame_wld_empties    = 0;
    int         endgame_mpc_empties    = 0;
    float       endgame_mpc_t          = 1.85f;
    int         endgame_mpc_leaf_exact = 12;
    int         num_threads            = 4;
    size_t      tt_mb               = 32;
    bool        mpc_enabled         = false;
    float       mpc_t_base          = 1.55f;
    bool        multi_stage_mpc     = false;
    bool        static_mpc          = false;
    bool        fast_gate           = false;
    float       fast_gate_mult      = 2.5f;
    bool        fast_move_order     = false;
    bool        midgame_lmr_v2      = false;
    bool        endgame_ladder      = false;
    bool        eg_wld_first        = false;
    bool        cut_asym_mpc        = false;
    float       cut_mpc_t_delta     = 0.12f;
    bool        mid_iir             = false;
    int         iir_min_depth       = 6;
    bool        mid_multicut        = false;
    int         multicut_m          = 6;
    int         multicut_c          = 3;
    bool        disable_lmr           = true;
    bool        mpc_no_recursive      = false;
    bool        mid_mpc_recursive      = false;
    int         d1_skip_moves_empties  = 20;
    bool        d2_tt_probe            = true;
    float       static_mpc_d2_t_offset = 0.35f;
    bool        mid_mpc_d3             = true;
    int         mo_1ply_top_k          = 5;
    int         etc_min_depth          = 6;
    bool        use_corr_hist          = false;
    float       corr_hist_scale        = 1.00f;
    bool        mpc_tt_store           = false;
    bool        use_ua_mpc             = false;
    float       ua_mpc_strength        = 1.00f;
    bool        edax_restart_per_game  = false;
    bool        forfeit_on_time        = false;
    std::shared_ptr<const eval::EndgameMoEval> mo_eval;
    std::shared_ptr<const eval::MidMoEval>     mid_mo_eval;
    std::string params_file;
    std::string log_csv;
    std::string trace_csv;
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
    double             p2c_total_sec   = 0.0;
    double             edax_total_sec  = 0.0;
    uint64_t           p2c_moves          = 0;
    uint64_t           edax_moves         = 0;
    double             p2c_avg_depth      = 0.0;
    int                g1_wins            = 0;
    int                g1_draws           = 0;
    int                g1_losses          = 0;
    int                g2_wins            = 0;
    int                g2_draws           = 0;
    int                g2_losses          = 0;
    int                exact_games        = 0;
    double             exact_avg_empties  = 0.0;
};

struct EdaxGameStats {
    double   p2c_sec             = 0.0;
    double   edax_sec            = 0.0;
    uint64_t p2c_moves           = 0;
    uint64_t edax_moves          = 0;
    uint64_t p2c_depth_sum       = 0;
    int      g1_wins             = 0;
    int      g1_draws            = 0;
    int      g1_losses           = 0;
    int      g2_wins             = 0;
    int      g2_draws            = 0;
    int      g2_losses           = 0;
    int      exact_games         = 0;
    uint64_t exact_first_emp_sum = 0;
};

struct EdaxTraceRow {
    int         pair_id         = 0;
    int         game_idx        = 0;
    int         p2c_is_black    = 0;
    int         final_p2c_diff  = 0;
    int         ply             = 0;
    int         empties         = 0;
    int         stm_is_black    = 0;
    int         is_p2c          = 0;
    std::string board_obf;
    std::string move_sq;
    double      p2c_score_discs = 0.0;
    int         p2c_depth       = 0;
    int         p2c_exact       = 0;
    uint64_t    p2c_nodes       = 0;
    int         soft_ms         = 0;
    int         hard_ms         = 0;
    int         rem_before_ms   = 0;
    double      move_ms         = 0.0;
};

inline std::string format_board_obf(const Board& b, bool stm_is_black) {
    const uint64_t black_bb = stm_is_black ? b.P : b.O;
    const uint64_t white_bb = stm_is_black ? b.O : b.P;
    std::string s;
    s.reserve(66);
    for (int sq = 0; sq < 64; ++sq) {
        const uint64_t bit = 1ULL << sq;
        if (black_bb & bit)      s.push_back('X');
        else if (white_bb & bit) s.push_back('O');
        else                     s.push_back('-');
    }
    s.push_back(' ');
    s.push_back(stm_is_black ? 'X' : 'O');
    return s;
}

template <typename Eval>
inline int play_single_edax_game(search::SearchEngine<Eval>& engine,
                                 EdaxProcess& edax,
                                 const XotOpening& op,
                                 bool engine_is_black,
                                 const search::SearchConfig& scfg,
                                 bool& ok,
                                 int& pass_count,
                                 int engine_game_time_ms,
                                 int edax_game_time_ms,
                                 int edax_level,
                                 EdaxGameStats* stats,
                                 std::vector<EdaxTraceRow>* trace_out = nullptr,
                                 int pair_id = 0,
                                 int game_idx = 0,
                                 bool forfeit_on_time = false) {
    ok = true;
    pass_count = 0;
    if (!edax.clear_board()) { ok = false; return 0; }
    const bool sync_edax_time = (edax_game_time_ms > 0);
    if (sync_edax_time) {
        const double g_sec = static_cast<double>(edax_game_time_ms) / 1000.0;
        if (!edax.set_time_settings(std::max(1, (edax_game_time_ms + 999) / 1000), 0, 0) ||
            !edax.set_time_left(true, g_sec, 0) ||
            !edax.set_time_left(false, g_sec, 0)) {
            ok = false;
            return 0;
        }
    }
    for (size_t i = 0; i < op.moves.size(); ++i) {
        const bool mv_is_black = ((i & 1u) == 0u);
        if (!edax.play_move(mv_is_black, op.moves[i])) { ok = false; return 0; }
    }

    Board b = op.board;
    int ply = op.ply;
    bool stm_is_black = ((ply & 1) == 0);
    int consec_pass = 0;
    double p2c_rem_d = static_cast<double>(engine_game_time_ms);
    double edax_rem_d = static_cast<double>(edax_game_time_ms);
    bool forfeited = false;
    int forfeit_diff = 0;
    const int genmove_timeout_ms = std::max(60000, edax_game_time_ms * 4 + 30000);
    (void)edax_level;
    int max_exact_emp = 0;
    const size_t trace_start_idx = (trace_out != nullptr) ? trace_out->size() : 0;

    while (b.empties() > 0 && consec_pass < 2) {
        const uint64_t m = bb::get_moves(b.P, b.O);
        if (m == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) break;
            double pass_ms = 0.0;
            if (stm_is_black == engine_is_black) {
                if (!edax.play_move(stm_is_black, MOVE_PASS)) { ok = false; break; }
            } else {
                const auto pt0 = std::chrono::steady_clock::now();
                const int emv = edax.genmove(stm_is_black, genmove_timeout_ms);
                const auto pt1 = std::chrono::steady_clock::now();
                pass_ms = std::chrono::duration<double, std::milli>(pt1 - pt0).count();
                if (emv != MOVE_PASS) { ok = false; break; }
                if (sync_edax_time) {
                    edax_rem_d -= pass_ms;
                    if (forfeit_on_time && edax_rem_d <= 0.0) {
                        forfeited = true;
                        forfeit_diff = 64;
                    }
                    if (edax_rem_d < 0.0) edax_rem_d = 0.0;
                }
            }
            if (trace_out != nullptr) {
                EdaxTraceRow tr{};
                tr.pair_id       = pair_id;
                tr.game_idx      = game_idx;
                tr.p2c_is_black  = engine_is_black ? 1 : 0;
                tr.ply           = ply;
                tr.empties       = b.empties();
                tr.stm_is_black  = stm_is_black ? 1 : 0;
                tr.is_p2c        = (stm_is_black == engine_is_black) ? 1 : 0;
                tr.board_obf     = format_board_obf(b, stm_is_black);
                tr.move_sq       = "pass";
                tr.rem_before_ms = (tr.is_p2c && engine_game_time_ms > 0)
                    ? static_cast<int>(std::max(0.0, std::ceil(p2c_rem_d)))
                    : 0;
                tr.move_ms       = pass_ms;
                trace_out->push_back(std::move(tr));
            }
            if (forfeited) break;
            ++pass_count;
            b = apply_pass(b);
            stm_is_black = !stm_is_black;
            ++consec_pass;
            continue;
        }
        consec_pass = 0;

        int sq = MOVE_NONE;
        if (stm_is_black == engine_is_black) {
            const int cur_emp = b.empties();
            const int cur_rem_int = (engine_game_time_ms > 0)
                ? static_cast<int>(std::max(5.0, std::ceil(p2c_rem_d)))
                : 0;
            const int rem_before = (engine_game_time_ms > 0)
                ? static_cast<int>(std::max(0.0, std::ceil(p2c_rem_d)))
                : 0;
            search::SearchConfig mcfg = scfg;
            if (engine_game_time_ms > 0) {
                mcfg.remaining_game_ms = cur_rem_int;
                search::compute_move_time_budget(cur_rem_int, cur_emp,
                                                 mcfg.soft_time_limit_ms, mcfg.time_limit_ms, &mcfg);
            }
            const auto mt0 = std::chrono::steady_clock::now();
            const auto r = engine.search(b.P, b.O, ply, mcfg);
            const auto mt1 = std::chrono::steady_clock::now();
            const double dt_s = std::chrono::duration<double>(mt1 - mt0).count();
            const double dt_ms = std::chrono::duration<double, std::milli>(mt1 - mt0).count();
            if (engine_game_time_ms > 0) {
                p2c_rem_d -= dt_ms;
                if (forfeit_on_time && p2c_rem_d <= 0.0) {
                    forfeited = true;
                    forfeit_diff = -64;
                }
                if (p2c_rem_d < 0.0) p2c_rem_d = 0.0;
            }
            if (r.exact_endgame && cur_emp > max_exact_emp) {
                max_exact_emp = cur_emp;
            }
            if (stats != nullptr) {
                stats->p2c_sec       += dt_s;
                stats->p2c_moves     += 1ULL;
                stats->p2c_depth_sum += static_cast<uint64_t>(std::max(0, r.completed_depth));
            }
            sq = r.best_move;
            if (sq < 0 || sq >= 64 || !((m >> sq) & 1ULL)) sq = bb::ctz(m);
            if (trace_out != nullptr) {
                EdaxTraceRow tr{};
                tr.pair_id         = pair_id;
                tr.game_idx        = game_idx;
                tr.p2c_is_black    = engine_is_black ? 1 : 0;
                tr.ply             = ply;
                tr.empties         = cur_emp;
                tr.stm_is_black    = stm_is_black ? 1 : 0;
                tr.is_p2c          = 1;
                tr.board_obf       = format_board_obf(b, stm_is_black);
                tr.move_sq         = move_to_string(sq);
                tr.p2c_score_discs = static_cast<double>(r.score) / static_cast<double>(SCORE_UNIT);
                tr.p2c_depth       = r.completed_depth;
                tr.p2c_exact       = r.exact_endgame ? 1 : 0;
                tr.p2c_nodes       = r.nodes;
                tr.soft_ms         = mcfg.soft_time_limit_ms;
                tr.hard_ms         = mcfg.time_limit_ms;
                tr.rem_before_ms   = rem_before;
                tr.move_ms         = dt_ms;
                trace_out->push_back(std::move(tr));
            }
            if (forfeited) break;
            if (!edax.play_move(stm_is_black, sq)) { ok = false; break; }
        } else {
            if (sync_edax_time) {
                if (!edax.set_time_left(stm_is_black, std::max(0.001, edax_rem_d / 1000.0), 0)) {
                    ok = false;
                    break;
                }
            }
            const auto et0 = std::chrono::steady_clock::now();
            sq = edax.genmove(stm_is_black, genmove_timeout_ms);
            const auto et1 = std::chrono::steady_clock::now();
            const double et_ms = std::chrono::duration<double, std::milli>(et1 - et0).count();
            if (sync_edax_time) {
                edax_rem_d -= et_ms;
                if (forfeit_on_time && edax_rem_d <= 0.0) {
                    forfeited = true;
                    forfeit_diff = 64;
                }
                if (edax_rem_d < 0.0) edax_rem_d = 0.0;
            }
            if (stats != nullptr) {
                stats->edax_sec   += std::chrono::duration<double>(et1 - et0).count();
                stats->edax_moves += 1ULL;
            }
            if (sq < 0 || sq >= 64 || !((m >> sq) & 1ULL)) {
                ok = false;
                break;
            }
            if (trace_out != nullptr) {
                EdaxTraceRow tr{};
                tr.pair_id      = pair_id;
                tr.game_idx     = game_idx;
                tr.p2c_is_black = engine_is_black ? 1 : 0;
                tr.ply          = ply;
                tr.empties      = b.empties();
                tr.stm_is_black = stm_is_black ? 1 : 0;
                tr.is_p2c       = 0;
                tr.board_obf    = format_board_obf(b, stm_is_black);
                tr.move_sq      = move_to_string(sq);
                tr.move_ms      = et_ms;
                trace_out->push_back(std::move(tr));
            }
            if (forfeited) break;
        }

        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        stm_is_black = !stm_is_black;
        ++ply;
    }

    if (stats != nullptr && max_exact_emp > 0) {
        ++stats->exact_games;
        stats->exact_first_emp_sum += static_cast<uint64_t>(max_exact_emp);
    }
    const int stm_diff = final_disc_diff(b.P, b.O);
    const int p2c_diff = forfeited
        ? forfeit_diff
        : ((stm_is_black == engine_is_black) ? stm_diff : -stm_diff);
    if (trace_out != nullptr) {
        for (size_t i = trace_start_idx; i < trace_out->size(); ++i) {
            (*trace_out)[i].final_p2c_diff = p2c_diff;
        }
    }
    return p2c_diff;
}

template <typename Eval>
inline int play_single_edax_game(search::SearchEngine<Eval>& engine,
                                 EdaxProcess& edax,
                                 const XotOpening& op,
                                 bool engine_is_black,
                                 const search::SearchConfig& scfg,
                                 bool& ok,
                                 int& pass_count) {
    return play_single_edax_game(engine, edax, op, engine_is_black, scfg, ok, pass_count,
                                 0, 0, 60, nullptr);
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
    std::vector<EdaxGameStats> thread_stats(static_cast<size_t>(nthreads));
    std::ofstream trace_ofs;
    const bool write_trace = !cfg.trace_csv.empty();
    if (write_trace) {
        trace_ofs.open(cfg.trace_csv, std::ios::trunc);
        if (trace_ofs) {
            trace_ofs << "pair_id,game_idx,p2c_is_black,final_p2c_diff,ply,empties,stm_is_black,is_p2c,"
                         "board_obf,move_sq,p2c_score_discs,p2c_depth,p2c_exact,p2c_nodes,soft_ms,hard_ms,rem_before_ms,move_ms\n";
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthreads));

    for (int tid = 0; tid < nthreads; ++tid) {
        workers.emplace_back([&, tid]() {
            EdaxProcess edax;
            if (!cfg.edax_restart_per_game) {
                if (!edax.start(cfg.edax_bin, cfg.edax_level, 1, cfg.eval_file,
                                cfg.edax_move_time_ms, cfg.edax_game_time_ms)) {
                    start_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            search::TranspositionTable tt(cfg.tt_mb);
            search::SearchEngine<Eval> engine(tt, mpc, base_eval);
            engine.set_endgame_mo(cfg.mo_eval);
            engine.set_midgame_mo(cfg.mid_mo_eval);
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
            scfg.fast_gate             = cfg.fast_gate;
            scfg.fast_gate_mult        = cfg.fast_gate_mult;
            scfg.fast_move_order       = cfg.fast_move_order;
            scfg.midgame_lmr_v2        = cfg.midgame_lmr_v2;
            scfg.endgame_ladder        = cfg.endgame_ladder;
            scfg.eg_wld_first          = cfg.eg_wld_first;
            scfg.cut_asym_mpc          = cfg.cut_asym_mpc;
            scfg.cut_mpc_t_delta       = cfg.cut_mpc_t_delta;
            scfg.mid_iir               = cfg.mid_iir;
            scfg.iir_min_depth         = cfg.iir_min_depth;
            scfg.mid_multicut          = cfg.mid_multicut;
            scfg.multicut_m            = cfg.multicut_m;
            scfg.multicut_c            = cfg.multicut_c;
            scfg.disable_lmr           = cfg.disable_lmr;
            scfg.mpc_no_recursive      = cfg.mpc_no_recursive;
            scfg.mid_mpc_recursive      = cfg.mid_mpc_recursive;
            scfg.d1_skip_moves_empties  = cfg.d1_skip_moves_empties;
            scfg.d2_tt_probe            = cfg.d2_tt_probe;
            scfg.static_mpc_d2_t_offset = cfg.static_mpc_d2_t_offset;
            scfg.mid_mpc_d3             = cfg.mid_mpc_d3;
            scfg.mo_1ply_top_k          = cfg.mo_1ply_top_k;
            scfg.etc_min_depth          = cfg.etc_min_depth;
            scfg.use_corr_hist          = cfg.use_corr_hist;
            scfg.corr_hist_scale        = cfg.corr_hist_scale;
            scfg.mpc_tt_store           = cfg.mpc_tt_store;
            scfg.use_ua_mpc             = cfg.use_ua_mpc;
            scfg.ua_mpc_strength        = cfg.ua_mpc_strength;
            if (!cfg.params_file.empty()) {
                (void)search::load_search_params_file(cfg.params_file, scfg);
            }

            auto& tstats = thread_stats[static_cast<size_t>(tid)];
            while (true) {
                const int pid = next_pair.fetch_add(1, std::memory_order_relaxed);
                if (pid >= cfg.num_pairs) break;
                const XotOpening& op = openings[static_cast<size_t>(pid) % openings.size()];
                bool ok1 = true, ok2 = false;
                int p1 = 0, p2 = 0;
                int d_black = 0, d_white = 0;
                EdaxGameStats pair_stats{};
                std::vector<EdaxTraceRow> trace_rows;
                std::vector<EdaxTraceRow>* trace_ptr = write_trace ? &trace_rows : nullptr;
                if ((cfg.edax_restart_per_game || !edax.is_running()) &&
                    !edax.start(cfg.edax_bin, cfg.edax_level, 1, cfg.eval_file,
                                cfg.edax_move_time_ms, cfg.edax_game_time_ms)) {
                    ok1 = false;
                    start_ok.store(false, std::memory_order_relaxed);
                } else {
                    tt.clear();
                    engine.clear_aux_tt();
                    d_black = play_single_edax_game(
                        engine, edax, op, true, scfg, ok1, p1,
                        cfg.engine_game_time_ms, cfg.edax_game_time_ms, cfg.edax_level, &pair_stats,
                        trace_ptr, pid, 0, cfg.forfeit_on_time
                    );
                    if (!ok1) edax.close();
                }
                if (ok1) {
                    ok2 = true;
                    if ((cfg.edax_restart_per_game || !edax.is_running()) &&
                        !edax.start(cfg.edax_bin, cfg.edax_level, 1, cfg.eval_file,
                                    cfg.edax_move_time_ms, cfg.edax_game_time_ms)) {
                        ok2 = false;
                        start_ok.store(false, std::memory_order_relaxed);
                    } else {
                        tt.clear();
                        engine.clear_aux_tt();
                        d_white = play_single_edax_game(
                            engine, edax, op, false, scfg, ok2, p2,
                            cfg.engine_game_time_ms, cfg.edax_game_time_ms, cfg.edax_level, &pair_stats,
                            trace_ptr, pid, 1, cfg.forfeit_on_time
                        );
                        if (!ok2) edax.close();
                    }
                }
                if (!ok1)      proto_errs.fetch_add(1, std::memory_order_relaxed);
                else if (!ok2) proto_errs.fetch_add(1, std::memory_order_relaxed);

                if (ok1 && ok2) {
                    pass_sum.fetch_add(p1 + p2, std::memory_order_relaxed);
                    tstats.p2c_sec             += pair_stats.p2c_sec;
                    tstats.edax_sec            += pair_stats.edax_sec;
                    tstats.p2c_moves           += pair_stats.p2c_moves;
                    tstats.edax_moves          += pair_stats.edax_moves;
                    tstats.p2c_depth_sum       += pair_stats.p2c_depth_sum;
                    tstats.exact_games         += pair_stats.exact_games;
                    tstats.exact_first_emp_sum += pair_stats.exact_first_emp_sum;
                    if (d_black > 0)      ++tstats.g1_wins;
                    else if (d_black < 0) ++tstats.g1_losses;
                    else                  ++tstats.g1_draws;
                    if (d_white > 0)      ++tstats.g2_wins;
                    else if (d_white < 0) ++tstats.g2_losses;
                    else                  ++tstats.g2_draws;

                    std::lock_guard<std::mutex> lk(sprt_mtx);
                    agg.record_pair(d_black, d_white);
                    if (write_trace && trace_ofs) {
                        for (const auto& tr : trace_rows) {
                            trace_ofs << tr.pair_id << ',' << tr.game_idx << ',' << tr.p2c_is_black << ','
                                      << tr.final_p2c_diff << ',' << tr.ply << ',' << tr.empties << ','
                                      << tr.stm_is_black << ',' << tr.is_p2c << ',' << tr.board_obf << ','
                                      << tr.move_sq << ',';
                            if (tr.is_p2c) {
                                trace_ofs << std::fixed << std::setprecision(3) << tr.p2c_score_discs
                                          << ',' << tr.p2c_depth << ',' << tr.p2c_exact << ',' << tr.p2c_nodes;
                            } else {
                                trace_ofs << "0,0,0,0";
                            }
                            trace_ofs << ',' << tr.soft_ms << ',' << tr.hard_ms << ',' << tr.rem_before_ms
                                      << ',' << std::fixed << std::setprecision(3) << tr.move_ms << '\n';
                        }
                    }
                }
            }
        });
    }
    for (auto& th : workers) th.join();
    const auto t1 = std::chrono::steady_clock::now();

    if (!start_ok.load(std::memory_order_relaxed) && agg.total_games() == 0) {
        return out;
    }

    EdaxGameStats agg_stats{};
    for (const auto& ts : thread_stats) {
        agg_stats.p2c_sec             += ts.p2c_sec;
        agg_stats.edax_sec            += ts.edax_sec;
        agg_stats.p2c_moves           += ts.p2c_moves;
        agg_stats.edax_moves          += ts.edax_moves;
        agg_stats.p2c_depth_sum       += ts.p2c_depth_sum;
        agg_stats.g1_wins             += ts.g1_wins;
        agg_stats.g1_draws            += ts.g1_draws;
        agg_stats.g1_losses           += ts.g1_losses;
        agg_stats.g2_wins             += ts.g2_wins;
        agg_stats.g2_draws            += ts.g2_draws;
        agg_stats.g2_losses           += ts.g2_losses;
        agg_stats.exact_games         += ts.exact_games;
        agg_stats.exact_first_emp_sum += ts.exact_first_emp_sum;
    }

    out.available         = true;
    out.games             = agg.total_games();
    out.wins              = agg.wins();
    out.draws             = agg.draws();
    out.losses            = agg.losses();
    out.protocol_errors   = proto_errs.load(std::memory_order_relaxed);
    out.pass_syncs        = pass_sum.load(std::memory_order_relaxed);
    out.penta             = agg.pentanomial();
    out.win_rate          = agg.mean_score();
    out.avg_disc_diff     = agg.avg_disc_diff();
    out.elo               = agg.elo();
    out.elo_ci95          = agg.elo_ci95();
    out.elapsed_sec       = std::chrono::duration<double>(t1 - t0).count();
    out.p2c_total_sec     = agg_stats.p2c_sec;
    out.edax_total_sec    = agg_stats.edax_sec;
    out.p2c_moves         = agg_stats.p2c_moves;
    out.edax_moves        = agg_stats.edax_moves;
    out.p2c_avg_depth     = (agg_stats.p2c_moves > 0)
        ? (static_cast<double>(agg_stats.p2c_depth_sum) / static_cast<double>(agg_stats.p2c_moves))
        : 0.0;
    out.g1_wins           = agg_stats.g1_wins;
    out.g1_draws          = agg_stats.g1_draws;
    out.g1_losses         = agg_stats.g1_losses;
    out.g2_wins           = agg_stats.g2_wins;
    out.g2_draws          = agg_stats.g2_draws;
    out.g2_losses         = agg_stats.g2_losses;
    out.exact_games       = agg_stats.exact_games;
    out.exact_avg_empties = (agg_stats.exact_games > 0)
        ? (static_cast<double>(agg_stats.exact_first_emp_sum) / static_cast<double>(agg_stats.exact_games))
        : 0.0;

    if (!cfg.log_csv.empty()) {
        bool need_header = false;
        {
            std::ifstream check(cfg.log_csv);
            need_header = !check.good() || (check.peek() == std::ifstream::traits_type::eof());
        }
        std::ofstream ofs(cfg.log_csv, std::ios::app);
        if (ofs) {
            if (need_header) {
                ofs << "gen_id,model,edax_level,games,wins,draws,losses,win_rate,avg_disc_diff,elo,elo_ci95,elapsed_sec,p2c_sec_per_game,edax_sec_per_game,p2c_avg_depth\n";
            }
            const double p2c_spg  = (out.games > 0) ? (out.p2c_total_sec / static_cast<double>(out.games)) : 0.0;
            const double edax_spg = (out.games > 0) ? (out.edax_total_sec / static_cast<double>(out.games)) : 0.0;
            ofs << cfg.gen_id << ',' << cfg.model_name << ',' << cfg.edax_level << ','
                << out.games << ',' << out.wins << ',' << out.draws << ',' << out.losses << ','
                << out.win_rate << ',' << out.avg_disc_diff << ',' << out.elo << ','
                << out.elo_ci95 << ',' << out.elapsed_sec << ','
                << p2c_spg << ',' << edax_spg << ',' << out.p2c_avg_depth << '\n';
        }
    }
    return out;
}

} // namespace p2c::arena
