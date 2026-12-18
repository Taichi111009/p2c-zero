#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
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
        uint64_t cap = requested_capacity;
        if (cap == 0ULL && !truncate_existing) {
            struct stat pre_st{};
            if (::stat(path.c_str(), &pre_st) != 0 ||
                static_cast<uint64_t>(pre_st.st_size) < sizeof(RingBufferHeader) + sizeof(TrainingSample)) {
                return false;
            }
            cap = (static_cast<uint64_t>(pre_st.st_size) - sizeof(RingBufferHeader)) / sizeof(TrainingSample);
        }
        if (cap == 0ULL) return false;

        int flags = O_RDWR | O_CREAT;
        fd_ = ::open(path.c_str(), flags, 0644);
        if (fd_ < 0) return false;

        const uint64_t expected_bytes = sizeof(RingBufferHeader) + cap * sizeof(TrainingSample);

        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            close();
            return false;
        }

        const bool init_new = truncate_existing || (st.st_size == 0);
        if (!init_new && static_cast<uint64_t>(st.st_size) != expected_bytes) {
            close();
            return false;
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

        if (init_new) {
            RingBufferHeader fresh{};
            std::memcpy(fresh.magic, "P2CRING\0", 8);
            fresh.version       = 1u;
            fresh.current_gen   = 0u;
            fresh.capacity      = cap;
            fresh.write_pos     = 0ULL;
            fresh.total_written = 0ULL;
            *hdr_ = fresh;
            sync();
        } else if (std::memcmp(hdr_->magic, "P2CRING\0", 8) != 0 ||
                   hdr_->version != 1u ||
                   hdr_->capacity != cap ||
                   hdr_->write_pos >= cap) {
            close();
            return false;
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

// Phase B 32B training sample with Q8 targets, pairing metadata, and DCR provenance.
struct alignas(32) Sample32 {
    uint64_t P;              // +0  (8B) Side-to-move bitboard
    uint64_t O;              // +8  (8B) Opponent bitboard
    int16_t  leaf_val_q8;    // +16 (2B) Clean search value (1 disc = 256, [-16384, +16384], P perspective)
    int16_t  td_anchor_q8;   // +18 (2B) eg=18 pass-aware TD(lambda) value (1 disc = 256, P perspective)
    int16_t  root_q_q8;      // +20 (2B) Pair: root perspective branch search value (1 disc = 256)
    uint16_t weight_q8;      // +22 (2B) Sample reliability weight (1.0 = 256, 0 = padding slot)
    uint8_t  ply;            // +24 (1B) Ply [0..59]
    uint8_t  flags;          // +25 (1B) Sample32Flags
    uint8_t  depth_eff;      // +26 (1B) Teacher search depth (4, 8, 10, 64=exact)
    uint8_t  lambda_q8;      // +27 (1B) Blend lambda (0..255 -> 0..1; EXACT=0, LEAF/OFFPOLICY=255)
    uint16_t gen_id;         // +28 (2B) Generating generation ID
    uint16_t pair_salt;      // +30 (2B) Pair consistency tag (must match across even/odd slots)
};
static_assert(sizeof(Sample32) == 32, "Sample32 must be exactly 32 bytes");

struct Sample32Pair {
    Sample32 first;
    Sample32 second;
};

struct alignas(64) RingBufferHeaderV2 {
    char     magic[8];       // "P2CRNG2\0"
    uint32_t version;        // 2
    uint32_t current_gen;    // Active generation id
    uint64_t capacity;       // Always even, >= 2
    uint64_t write_pos;      // Next slot index [0, capacity)
    uint64_t total_written;  // Monotonic count of slots written (including padding if any)
    uint32_t next_pair_salt; // Monotonic 16-bit non-zero pair salt source
    uint8_t  reserved[20];
};
static_assert(sizeof(RingBufferHeaderV2) == 64, "RingBufferHeaderV2 must be 64 bytes");

struct alignas(8) Ownership16 {
    uint64_t final_P = 0ULL; // Terminal discs of this sample's side-to-move (0 & 0 = invalid/off-policy)
    uint64_t final_O = 0ULL; // Terminal discs of this sample's opponent
    bool valid() const noexcept { return (final_P | final_O) != 0ULL && (final_P & final_O) == 0ULL; }
};
static_assert(sizeof(Ownership16) == 16, "Ownership16 must be exactly 16 bytes");

struct alignas(64) OwnershipHeader {
    char     magic[8];   // "P2COWN1\0"
    uint32_t version;    // 1
    uint32_t reserved0;  // 0
    uint64_t capacity;   // Must match RingBufferHeaderV2::capacity
    uint8_t  reserved[40];
};
static_assert(sizeof(OwnershipHeader) == 64, "OwnershipHeader must be 64 bytes");

class MmapRingBufferV2 {
public:
    MmapRingBufferV2() = default;

    ~MmapRingBufferV2() {
        close();
    }

    MmapRingBufferV2(const MmapRingBufferV2&) = delete;
    MmapRingBufferV2& operator=(const MmapRingBufferV2&) = delete;

    // Open or create persistent mmap v2 ring holding even capacity of Sample32 slots.
    // When requested_capacity == 0 && !truncate_existing, infers capacity from existing file size.
    bool open(const std::string& path, uint64_t requested_capacity,
              bool truncate_existing = false, bool read_only = false,
              bool enable_ownership = false) {
        close();

        uint64_t cap = requested_capacity & ~1ULL;
        if (requested_capacity == 0ULL && (!truncate_existing || read_only)) {
            struct stat pre_st{};
            if (::stat(path.c_str(), &pre_st) != 0 ||
                static_cast<uint64_t>(pre_st.st_size) < sizeof(RingBufferHeaderV2) + 2ULL * sizeof(Sample32)) {
                return false;
            }
            cap = ((static_cast<uint64_t>(pre_st.st_size) - sizeof(RingBufferHeaderV2)) / sizeof(Sample32)) & ~1ULL;
        }
        if (cap < 2ULL) return false;

        int flags = read_only ? O_RDONLY : (O_RDWR | O_CREAT);
        fd_ = ::open(path.c_str(), flags, 0644);
        if (fd_ < 0) return false;

        const uint64_t expected_bytes = sizeof(RingBufferHeaderV2) + cap * sizeof(Sample32);
        const std::string own_path = path + ".own";
        const uint64_t own_expected_bytes = sizeof(OwnershipHeader) + cap * sizeof(Ownership16);

        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            close();
            return false;
        }

        if (read_only) {
            if (static_cast<uint64_t>(st.st_size) != expected_bytes) {
                close();
                return false;
            }
            void* ptr = ::mmap(nullptr, static_cast<size_t>(expected_bytes),
                               PROT_READ, MAP_PRIVATE, fd_, 0);
            if (ptr == MAP_FAILED) {
                close();
                return false;
            }
            read_only_ = true;
            mapped_ = ptr;
            mapped_bytes_ = static_cast<size_t>(expected_bytes);
            hdr_ = reinterpret_cast<RingBufferHeaderV2*>(ptr);
            data_ = reinterpret_cast<Sample32*>(
                reinterpret_cast<uint8_t*>(ptr) + sizeof(RingBufferHeaderV2)
            );
            if (std::memcmp(hdr_->magic, "P2CRNG2\0", 8) != 0 ||
                hdr_->version != 2u ||
                hdr_->capacity != cap ||
                hdr_->write_pos >= cap) {
                close();
                return false;
            }
            // Optional .own sidecar in read-only mode (missing/mismatched -> has_ownership() == false)
            own_fd_ = ::open(own_path.c_str(), O_RDONLY);
            if (own_fd_ >= 0) {
                struct stat own_st{};
                if (::fstat(own_fd_, &own_st) == 0 &&
                    static_cast<uint64_t>(own_st.st_size) == own_expected_bytes) {
                    void* optr = ::mmap(nullptr, static_cast<size_t>(own_expected_bytes),
                                        PROT_READ, MAP_PRIVATE, own_fd_, 0);
                    if (optr != MAP_FAILED) {
                        own_mapped_ = optr;
                        own_mapped_bytes_ = static_cast<size_t>(own_expected_bytes);
                        own_hdr_ = reinterpret_cast<OwnershipHeader*>(optr);
                        own_data_ = reinterpret_cast<Ownership16*>(
                            reinterpret_cast<uint8_t*>(optr) + sizeof(OwnershipHeader)
                        );
                        if (std::memcmp(own_hdr_->magic, "P2COWN1\0", 8) != 0 ||
                            own_hdr_->version != 1u ||
                            own_hdr_->capacity != cap) {
                            close_ownership();
                        }
                    } else {
                        close_ownership();
                    }
                } else {
                    close_ownership();
                }
            }
            return true;
        }

        const bool init_new = truncate_existing || (st.st_size == 0);
        if (!init_new && static_cast<uint64_t>(st.st_size) != expected_bytes) {
            close();
            return false;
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

        read_only_ = false;
        mapped_ = ptr;
        mapped_bytes_ = static_cast<size_t>(expected_bytes);
        hdr_ = reinterpret_cast<RingBufferHeaderV2*>(ptr);
        data_ = reinterpret_cast<Sample32*>(
            reinterpret_cast<uint8_t*>(ptr) + sizeof(RingBufferHeaderV2)
        );

        if (init_new) {
            RingBufferHeaderV2 fresh{};
            std::memcpy(fresh.magic, "P2CRNG2\0", 8);
            fresh.version        = 2u;
            fresh.current_gen    = 0u;
            fresh.capacity       = cap;
            fresh.write_pos      = 0ULL;
            fresh.total_written  = 0ULL;
            fresh.next_pair_salt = 1u;
            *hdr_ = fresh;
            sync();
        } else if (std::memcmp(hdr_->magic, "P2CRNG2\0", 8) != 0 ||
                   hdr_->version != 2u ||
                   hdr_->capacity != cap ||
                   hdr_->write_pos >= cap) {
            close();
            return false;
        }

        if (init_new && !enable_ownership) {
            std::remove(own_path.c_str());
        }
        bool open_own = enable_ownership;
        if (!open_own && !init_new) {
            struct stat probe_st{};
            if (::stat(own_path.c_str(), &probe_st) == 0) {
                open_own = true;
            }
        }
        if (open_own) {
            own_fd_ = ::open(own_path.c_str(), O_RDWR | O_CREAT, 0644);
            struct stat own_st{};
            bool ok = (own_fd_ >= 0) && (::fstat(own_fd_, &own_st) == 0);
            const bool own_init_new = ok && (init_new || (own_st.st_size == 0));
            if (ok && !own_init_new && static_cast<uint64_t>(own_st.st_size) != own_expected_bytes) {
                ok = false;
            }
            if (ok && own_init_new) {
                if (::ftruncate(own_fd_, 0) != 0 ||
                    ::ftruncate(own_fd_, static_cast<off_t>(own_expected_bytes)) != 0) {
                    ok = false;
                }
            }
            if (ok) {
                void* optr = ::mmap(nullptr, static_cast<size_t>(own_expected_bytes),
                                    PROT_READ | PROT_WRITE, MAP_SHARED, own_fd_, 0);
                if (optr == MAP_FAILED) {
                    ok = false;
                } else {
                    own_mapped_ = optr;
                    own_mapped_bytes_ = static_cast<size_t>(own_expected_bytes);
                    own_hdr_ = reinterpret_cast<OwnershipHeader*>(optr);
                    own_data_ = reinterpret_cast<Ownership16*>(
                        reinterpret_cast<uint8_t*>(optr) + sizeof(OwnershipHeader)
                    );
                    if (own_init_new) {
                        OwnershipHeader ofresh{};
                        std::memcpy(ofresh.magic, "P2COWN1\0", 8);
                        ofresh.version   = 1u;
                        ofresh.reserved0 = 0u;
                        ofresh.capacity  = cap;
                        *own_hdr_ = ofresh;
                        sync();
                    } else if (std::memcmp(own_hdr_->magic, "P2COWN1\0", 8) != 0 ||
                               own_hdr_->version != 1u ||
                               own_hdr_->capacity != cap) {
                        ok = false;
                    }
                }
            }
            if (!ok) {
                if (enable_ownership) {
                    close();
                    return false;
                }
                close_ownership();
            }
        }
        return true;
    }

    void close() noexcept {
        close_ownership();
        if (mapped_ != nullptr && mapped_ != MAP_FAILED) {
            if (!read_only_) {
                ::msync(mapped_, mapped_bytes_, MS_SYNC);
            }
            ::munmap(mapped_, mapped_bytes_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = -1;
        read_only_ = false;
        mapped_ = nullptr;
        mapped_bytes_ = 0;
        hdr_ = nullptr;
        data_ = nullptr;
    }

    void sync() noexcept {
        if (mapped_ != nullptr && !read_only_) {
            ::msync(mapped_, mapped_bytes_, MS_SYNC);
        }
        if (own_mapped_ != nullptr && !read_only_) {
            ::msync(own_mapped_, own_mapped_bytes_, MS_SYNC);
        }
    }

    bool is_open() const noexcept { return mapped_ != nullptr; }
    bool has_ownership() const noexcept { return own_data_ != nullptr; }

    Ownership16 ownership_at_logical(uint64_t logical_idx) const noexcept {
        return own_data_ ? own_data_[logical_to_physical(logical_idx)] : Ownership16{};
    }

    uint64_t capacity() const noexcept { return hdr_ ? hdr_->capacity : 0ULL; }
    uint64_t write_pos() const noexcept { return hdr_ ? hdr_->write_pos : 0ULL; }
    uint64_t total_written() const noexcept { return hdr_ ? hdr_->total_written : 0ULL; }
    uint64_t size() const noexcept {
        if (!hdr_) return 0ULL;
        return std::min(hdr_->total_written, hdr_->capacity);
    }

    uint32_t current_gen() const noexcept { return hdr_ ? hdr_->current_gen : 0u; }
    void set_current_gen(uint32_t g) noexcept {
        if (hdr_ && !read_only_) hdr_->current_gen = g;
    }

    // Thread-safe atomic append of singles and aligned (2k, 2k+1) PV1/PV2 pairs.
    void append_samples(const std::vector<Sample32>& singles,
                        const std::vector<std::pair<Sample32, Sample32>>& pairs,
                        const std::vector<Ownership16>* single_owns = nullptr) {
        if (!is_open() || read_only_ || (singles.empty() && pairs.empty())) return;

        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t cap = hdr_->capacity;
        uint64_t wp = hdr_->write_pos;
        uint64_t written = 0ULL;
        size_t single_idx = 0;

        auto advance_wp = [&]() noexcept {
            ++wp;
            if (wp >= cap) wp = 0ULL;
            ++written;
        };

        if (!pairs.empty()) {
            // Align to even slot boundary so each pair sits at contiguous (2k, 2k+1)
            if ((wp & 1ULL) != 0ULL) {
                if (single_idx < singles.size()) {
                    const size_t sidx = single_idx++;
                    Sample32 s = singles[sidx];
                    s.flags = static_cast<uint8_t>(s.flags & ~(S32_PAIR_FIRST | S32_PAIR_SECOND));
                    s.pair_salt = 0u;
                    data_[wp] = s;
                    if (own_data_ != nullptr) {
                        own_data_[wp] = (single_owns != nullptr && sidx < single_owns->size())
                            ? (*single_owns)[sidx] : Ownership16{};
                    }
                } else {
                    Sample32 pad{};
                    pad.weight_q8 = 0u;
                    pad.flags = S32_NONE;
                    pad.pair_salt = 0u;
                    data_[wp] = pad;
                    if (own_data_ != nullptr) {
                        own_data_[wp] = Ownership16{};
                    }
                }
                advance_wp();
            }

            for (const auto& pr : pairs) {
                uint16_t salt = static_cast<uint16_t>(hdr_->next_pair_salt++ & 0xFFFFu);
                if (salt == 0u) {
                    salt = static_cast<uint16_t>(hdr_->next_pair_salt++ & 0xFFFFu);
                    if (salt == 0u) salt = 1u;
                }
                Sample32 s1 = pr.first;
                Sample32 s2 = pr.second;
                s1.flags = static_cast<uint8_t>((s1.flags & ~S32_PAIR_SECOND) | S32_PAIR_FIRST);
                s1.pair_salt = salt;
                s2.flags = static_cast<uint8_t>((s2.flags & ~S32_PAIR_FIRST) | S32_PAIR_SECOND);
                s2.pair_salt = salt;

                // Because cap is even and wp is even, wp + 1 < cap always holds.
                data_[wp] = s1;
                data_[wp + 1ULL] = s2;
                if (own_data_ != nullptr) {
                    own_data_[wp] = Ownership16{};
                    own_data_[wp + 1ULL] = Ownership16{};
                }
                wp += 2ULL;
                if (wp >= cap) wp = 0ULL;
                written += 2ULL;
            }
        }

        while (single_idx < singles.size()) {
            const size_t sidx = single_idx++;
            Sample32 s = singles[sidx];
            s.flags = static_cast<uint8_t>(s.flags & ~(S32_PAIR_FIRST | S32_PAIR_SECOND));
            s.pair_salt = 0u;
            data_[wp] = s;
            if (own_data_ != nullptr) {
                own_data_[wp] = (single_owns != nullptr && sidx < single_owns->size())
                    ? (*single_owns)[sidx] : Ownership16{};
            }
            advance_wp();
        }

        hdr_->write_pos = wp;
        hdr_->total_written += written;
    }

    const Sample32& at(uint64_t idx) const noexcept {
        return data_[idx % hdr_->capacity];
    }

    bool is_wrapped() const noexcept {
        return hdr_ != nullptr && hdr_->capacity > 0ULL && hdr_->total_written >= hdr_->capacity;
    }

    uint64_t logical_to_physical(uint64_t logical_idx) const noexcept {
        const uint64_t cap = hdr_->capacity;
        if (hdr_->total_written < cap) return logical_idx;
        const uint64_t wp = hdr_->write_pos;
        const uint64_t pos = wp + logical_idx;
        return (pos >= cap) ? (pos - cap) : pos;
    }

    const Sample32& at_logical(uint64_t logical_idx) const noexcept {
        return data_[logical_to_physical(logical_idx)];
    }

    // Sample valid (non-padding) Sample32 entries, retrying when weight_q8 == 0 padding is drawn.
    std::vector<Sample32> sample_batch_v2(size_t batch_size,
                                          uint64_t seed,
                                          uint64_t window_size = 0,
                                          double recent_ratio = 0.80) const {
        std::vector<Sample32> out;
        if (!hdr_) return out;
        const uint64_t sz  = size();
        const uint64_t cap = hdr_->capacity;
        const uint64_t wp  = hdr_->write_pos;
        if (sz == 0 || cap == 0 || batch_size == 0) return out;
        out.reserve(batch_size);

        uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
        auto next_u64 = [&]() noexcept -> uint64_t {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };

        const bool use_window = (window_size > 0 && window_size < sz);
        const uint64_t ratio_thresh = static_cast<uint64_t>(std::clamp(recent_ratio, 0.0, 1.0) * 10000.0);
        const size_t max_attempts = batch_size * 16u + 256u;

        for (size_t att = 0; att < max_attempts && out.size() < batch_size; ++att) {
            uint64_t idx = 0;
            if (use_window && (next_u64() % 10000ULL) < ratio_thresh) {
                const uint64_t back = 1ULL + (next_u64() % window_size);
                idx = (wp >= back) ? (wp - back) : (wp + cap - back);
            } else {
                idx = next_u64() % sz;
            }
            const Sample32& s = at(idx);
            if (s.weight_q8 == 0u) continue;
            out.push_back(s);
        }
        return out;
    }

    // Sample verified PV1/PV2 sibling leaf pairs on aligned (2k, 2k+1) slots.
    // Normalizes each returned pair so first.root_q_q8 >= second.root_q_q8.
    size_t sample_pairs_v2(std::vector<Sample32Pair>& out,
                           size_t target_pairs,
                           uint64_t recent_window,
                           double recent_ratio,
                           double min_diff_discs,
                           double max_diff_discs,
                           uint64_t& rng_state) const {
        out.clear();
        if (!hdr_ || target_pairs == 0) return 0u;
        const uint64_t sz  = size();
        const uint64_t cap = hdr_->capacity;
        const uint64_t wp  = hdr_->write_pos;
        if (sz < 2ULL || cap < 2ULL) return 0u;
        out.reserve(target_pairs);

        auto next_u64 = [&]() noexcept -> uint64_t {
            uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };

        const bool use_window = (recent_window >= 2ULL && recent_window < sz);
        const uint64_t ratio_thresh = static_cast<uint64_t>(std::clamp(recent_ratio, 0.0, 1.0) * 10000.0);
        const size_t max_attempts = std::max<size_t>(target_pairs * 24u, 1024u);

        for (size_t att = 0; att < max_attempts && out.size() < target_pairs; ++att) {
            uint64_t idx = 0ULL;
            if (use_window && (next_u64() % 10000ULL) < ratio_thresh) {
                const uint64_t back = 1ULL + (next_u64() % recent_window);
                idx = (wp >= back) ? (wp - back) : (wp + cap - back);
            } else {
                idx = next_u64() % sz;
            }
            idx &= ~1ULL;
            if (idx + 1ULL >= sz) continue;
            if (hdr_->total_written >= cap && (idx == wp || idx + 1ULL == wp)) continue;

            Sample32 s1 = data_[idx];
            Sample32 s2 = data_[idx + 1ULL];
            if ((s1.flags & S32_PAIR_FIRST) == 0u || (s2.flags & S32_PAIR_SECOND) == 0u) continue;
            if (s1.pair_salt == 0u || s1.pair_salt != s2.pair_salt) continue;
            if (s1.weight_q8 == 0u || s2.weight_q8 == 0u) continue;

            const double y1 = q8_to_discs(s1.root_q_q8);
            const double y2 = q8_to_discs(s2.root_q_q8);
            const double dy = std::abs(y1 - y2);
            if (dy < min_diff_discs || dy > max_diff_discs) continue;

            if (y1 < y2) std::swap(s1, s2);
            out.push_back(Sample32Pair{s1, s2});
        }
        return out.size();
    }

private:
    void close_ownership() noexcept {
        if (own_mapped_ != nullptr && own_mapped_ != MAP_FAILED) {
            if (!read_only_) {
                ::msync(own_mapped_, own_mapped_bytes_, MS_SYNC);
            }
            ::munmap(own_mapped_, own_mapped_bytes_);
        }
        if (own_fd_ >= 0) {
            ::close(own_fd_);
        }
        own_fd_ = -1;
        own_mapped_ = nullptr;
        own_mapped_bytes_ = 0;
        own_hdr_ = nullptr;
        own_data_ = nullptr;
    }

    int fd_ = -1;
    bool read_only_ = false;
    void* mapped_ = nullptr;
    size_t mapped_bytes_ = 0;
    RingBufferHeaderV2* hdr_ = nullptr;
    Sample32* data_ = nullptr;
    int own_fd_ = -1;
    void* own_mapped_ = nullptr;
    size_t own_mapped_bytes_ = 0;
    OwnershipHeader* own_hdr_ = nullptr;
    Ownership16* own_data_ = nullptr;
    std::mutex mtx_;
};

} // namespace p2c::train
