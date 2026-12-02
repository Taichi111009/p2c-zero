#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "core/types.hpp"

namespace p2c::train {

// Zero-padding 24B persistent training sample matching docs/DESIGN.md §5.1.
struct alignas(8) TrainingSample {
    uint64_t P;             // +0  (8B) Side-to-move bitboard
    uint64_t O;             // +8  (8B) Opponent bitboard
    int16_t  search_score;  // +16 (2B) Search score (1 disc = 128)
    int8_t   final_diff;    // +18 (1B) Final game disc difference [-64, +64]
    uint8_t  ply;           // +19 (1B) Ply [0..60]
    uint8_t  flags;         // +20 (1B) FLAG_* bitmask
    uint8_t  search_depth;  // +21 (1B) Search depth of this position
    uint16_t gen_id;        // +22 (2B) Generating model generation ID
};
static_assert(sizeof(TrainingSample) == 24, "TrainingSample must be exactly 24 bytes");

struct alignas(64) RingBufferHeader {
    char     magic[8];      // "P2CRING\0"
    uint32_t version;       // 1
    uint32_t current_gen;   // Active generation id
    uint64_t capacity;      // Number of TrainingSample slots
    uint64_t write_pos;     // Next slot index [0, capacity)
    uint64_t total_written; // Monotonic count of samples written
    uint8_t  reserved[24];
};
static_assert(sizeof(RingBufferHeader) == 64, "RingBufferHeader must be 64 bytes");

class MmapRingBuffer {
public:
    MmapRingBuffer() = default;

    ~MmapRingBuffer() {
        close();
    }

    MmapRingBuffer(const MmapRingBuffer&) = delete;
    MmapRingBuffer& operator=(const MmapRingBuffer&) = delete;

    // Open or create persistent mmap ring file holding `requested_capacity` samples.
    // If file already exists with valid header and create_if_missing_only == false,
    // resumes write_pos / total_written / current_gen from disk (requires matching capacity).
    bool open(const std::string& path, uint64_t requested_capacity, bool truncate_existing = false) {
        close();
        if (requested_capacity == 0) return false;

        int flags = O_RDWR | O_CREAT;
        fd_ = ::open(path.c_str(), flags, 0644);
        if (fd_ < 0) return false;

        const uint64_t expected_bytes = sizeof(RingBufferHeader)
                                      + requested_capacity * sizeof(TrainingSample);

        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            close();
            return false;
        }

        bool init_new = truncate_existing || (st.st_size == 0);
        if (!init_new && static_cast<uint64_t>(st.st_size) != expected_bytes) {
            init_new = true;
        }

        if (init_new) {
            if (::ftruncate(fd_, static_cast<off_t>(expected_bytes)) != 0) {
                close();
                return false;
            }
        }

        void* ptr = ::mmap(nullptr, static_cast<size_t>(expected_bytes),
                           PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) {
            close();
            return false;
        }

        mapped_ = ptr;
        mapped_bytes_ = static_cast<size_t>(expected_bytes);
        hdr_ = reinterpret_cast<RingBufferHeader*>(ptr);
        data_ = reinterpret_cast<TrainingSample*>(
            reinterpret_cast<uint8_t*>(ptr) + sizeof(RingBufferHeader)
        );

        if (init_new ||
            std::memcmp(hdr_->magic, "P2CRING\0", 8) != 0 ||
            hdr_->version != 1u ||
            hdr_->capacity != requested_capacity ||
            hdr_->write_pos >= requested_capacity) {
            RingBufferHeader fresh{};
            std::memcpy(fresh.magic, "P2CRING\0", 8);
            fresh.version       = 1u;
            fresh.current_gen   = 0u;
            fresh.capacity      = requested_capacity;
            fresh.write_pos     = 0ULL;
            fresh.total_written = 0ULL;
            *hdr_ = fresh;
            sync();
        }
        return true;
    }

    void close() noexcept {
        if (mapped_ != nullptr && mapped_ != MAP_FAILED) {
            ::msync(mapped_, mapped_bytes_, MS_SYNC);
            ::munmap(mapped_, mapped_bytes_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = -1;
        mapped_ = nullptr;
        mapped_bytes_ = 0;
        hdr_ = nullptr;
        data_ = nullptr;
    }

    void sync() noexcept {
        if (mapped_ != nullptr) {
            ::msync(mapped_, mapped_bytes_, MS_SYNC);
        }
    }

    bool is_open() const noexcept { return mapped_ != nullptr; }

    uint64_t capacity() const noexcept { return hdr_ ? hdr_->capacity : 0ULL; }
    uint64_t write_pos() const noexcept { return hdr_ ? hdr_->write_pos : 0ULL; }
    uint64_t total_written() const noexcept { return hdr_ ? hdr_->total_written : 0ULL; }
    uint64_t size() const noexcept {
        if (!hdr_) return 0ULL;
        return std::min(hdr_->total_written, hdr_->capacity);
    }

    uint32_t current_gen() const noexcept { return hdr_ ? hdr_->current_gen : 0u; }
    void set_current_gen(uint32_t g) noexcept {
        if (hdr_) hdr_->current_gen = g;
    }

    // Apply per-game end & off-policy truncation flags before committing to ring buffer.
    static void finalize_game_flags(std::vector<TrainingSample>& samples, int last_offpolicy_idx = -1) noexcept {
        if (samples.empty()) return;
        const int n = static_cast<int>(samples.size());
        for (int i = 0; i < n; ++i) {
            samples[static_cast<size_t>(i)].flags &= static_cast<uint8_t>(~FLAG_GAME_END);
            if (i <= last_offpolicy_idx) {
                samples[static_cast<size_t>(i)].flags |= FLAG_OFFPOLICY_TRUNCATE;
            }
        }
        samples.back().flags |= FLAG_GAME_END;
    }

    // Thread-safe atomic per-game contiguous append with circular wrap-around.
    void append_game(std::vector<TrainingSample>& samples, int last_offpolicy_idx = -1) {
        if (!is_open() || samples.empty()) return;
        finalize_game_flags(samples, last_offpolicy_idx);

        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t cap = hdr_->capacity;
        uint64_t wp = hdr_->write_pos;
        const size_t n = samples.size();
        for (size_t i = 0; i < n; ++i) {
            data_[wp] = samples[i];
            ++wp;
            if (wp >= cap) wp = 0ULL;
        }
        hdr_->write_pos = wp;
        hdr_->total_written += static_cast<uint64_t>(n);
    }

    // Thread-safe atomic append for TreeStrap internal-node samples.
    // Marks every sample with FLAG_TREESTRAP_NODE | FLAG_GAME_END so Bellman
    // consistency never links unrelated adjacent TreeStrap nodes.
    void append_treestrap_samples(std::vector<TrainingSample>& samples) {
        if (!is_open() || samples.empty()) return;
        for (auto& s : samples) {
            s.flags |= static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_GAME_END);
        }

        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t cap = hdr_->capacity;
        uint64_t wp = hdr_->write_pos;
        const size_t n = samples.size();
        for (size_t i = 0; i < n; ++i) {
            data_[wp] = samples[i];
            ++wp;
            if (wp >= cap) wp = 0ULL;
        }
        hdr_->write_pos = wp;
        hdr_->total_written += static_cast<uint64_t>(n);
    }

    const TrainingSample& at(uint64_t idx) const noexcept {
        return data_[idx % hdr_->capacity];
    }

    uint64_t next_index(uint64_t idx) const noexcept {
        const uint64_t cap = hdr_->capacity;
        uint64_t nxt = idx + 1ULL;
        return (nxt >= cap) ? 0ULL : nxt;
    }

    // True iff `idx` is not marked FLAG_GAME_END and `next_index(idx)` is valid & not overwritten.
    bool has_next_in_game(uint64_t idx) const noexcept {
        if (!hdr_) return false;
        const TrainingSample& s = at(idx);
        if ((s.flags & FLAG_GAME_END) != 0u) return false;
        const uint64_t nxt = next_index(idx);
        if (nxt == hdr_->write_pos) return false;
        if (nxt >= size()) return false;
        return true;
    }

private:
    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t mapped_bytes_ = 0;
    RingBufferHeader* hdr_ = nullptr;
    TrainingSample* data_ = nullptr;
    std::mutex mtx_;
};

} // namespace p2c::train
