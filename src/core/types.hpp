#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace p2c {

// Single unified score space constants
// Endgame solver internal range: [-64, +64] (pure disc difference)
// Midgame search / TT / training sample range: [-8192, +8192] (1 disc = 128)
constexpr int SCORE_UNIT  = 128;
constexpr int SCORE_MAX   = 8192;   // 64 * 128
constexpr int SCORE_INF   = 16000;
constexpr int SCORE_ABORT = 30000;

constexpr uint8_t MOVE_NONE = 64;
constexpr uint8_t MOVE_PASS = 65;

// TrainingSample::flags bit definitions
constexpr uint8_t FLAG_ENDGAME_EXACT     = 1u << 0;
constexpr uint8_t FLAG_OFFPOLICY_TRUNCATE = 1u << 1;
constexpr uint8_t FLAG_GAME_END          = 1u << 2;
constexpr uint8_t FLAG_AFTER_PASS        = 1u << 3;
constexpr uint8_t FLAG_TREESTRAP_NODE    = 1u << 4;
constexpr uint8_t FLAG_BOUND_LOWER       = 1u << 5;
constexpr uint8_t FLAG_BOUND_UPPER       = 1u << 6;

// Phase B Sample32::flags bit definitions
enum Sample32Flags : uint8_t {
    S32_NONE             = 0,
    S32_ENDGAME_EXACT    = 1u << 0, // eg=18 exact oracle value (anchor == target)
    S32_OFFPOLICY_TRUNC  = 1u << 1, // downstream off-policy / pool move (anchor truncated, use leaf_val)
    S32_IS_LEAF_RESEARCH = 1u << 2, // d=4 MPC-OFF clean leaf re-search
    S32_PAIR_FIRST       = 1u << 3, // even slot: PV1 leaf (next slot is PV2 leaf)
    S32_PAIR_SECOND      = 1u << 4, // odd slot: PV2 leaf
    S32_ROOT_SIGN_NEG    = 1u << 5, // 1 if leaf-to-root perspective conversion multiplies by -1 (pass-aware)
    S32_IS_FORK          = 1u << 6, // originated from midgame ForkQueue
    S32_HIGH_SIGMA       = 1u << 7  // high uncertainty frontier sample
};

// Unified Q8 conversion helpers (1 disc = 256, distinct from search SCORE_UNIT = 128)
inline constexpr int16_t score128_to_q8(int sc128) noexcept {
    return static_cast<int16_t>(std::clamp(sc128 * 2, -16384, 16384));
}

inline int16_t discs_to_q8(double d) noexcept {
    return static_cast<int16_t>(std::lround(std::clamp(d, -64.0, 64.0) * 256.0));
}

inline constexpr double q8_to_discs(int16_t q8) noexcept {
    return static_cast<double>(q8) / 256.0;
}

// C++17 safe floor/ceil division by 128 avoiding negative right-shift UB/impl-def.
inline constexpr int floor_div128(int x) noexcept {
    return (x >= 0) ? (x / 128) : -((-x + 127) / 128);
}

inline constexpr int ceil_div128(int x) noexcept {
    return (x >= 0) ? ((x + 127) / 128) : -((-x) / 128);
}

// 4-quadrant masks (sq = row * 8 + col, bit 0 = a1, bit 63 = h8)
// Q0: rows 0..3, cols 0..3; Q1: rows 0..3, cols 4..7
// Q2: rows 4..7, cols 0..3; Q3: rows 4..7, cols 4..7
constexpr std::array<uint64_t, 4> QUADRANT_MASK = {
    0x0F0F0F0FULL,
    0xF0F0F0F0ULL,
    0x0F0F0F0F00000000ULL,
    0xF0F0F0F000000000ULL
};

constexpr std::array<uint8_t, 64> make_quadrant_bits() noexcept {
    std::array<uint8_t, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        int q = ((sq >> 2) & 1) | ((sq >> 4) & 2);
        arr[sq] = static_cast<uint8_t>(1u << q);
    }
    return arr;
}

constexpr std::array<uint8_t, 64> QUADRANT_BIT = make_quadrant_bits();

constexpr std::array<uint64_t, 16> make_parity_masks() noexcept {
    std::array<uint64_t, 16> arr{};
    for (int p = 0; p < 16; ++p) {
        uint64_t m = 0ULL;
        if (p & 1) m |= QUADRANT_MASK[0];
        if (p & 2) m |= QUADRANT_MASK[1];
        if (p & 4) m |= QUADRANT_MASK[2];
        if (p & 8) m |= QUADRANT_MASK[3];
        arr[p] = m;
    }
    return arr;
}

constexpr std::array<uint64_t, 16> PARITY_MASK = make_parity_masks();

constexpr std::array<uint64_t, 64> make_neighbor_masks() noexcept {
    std::array<uint64_t, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        int r0 = sq >> 3;
        int c0 = sq & 7;
        uint64_t mask = 0ULL;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int r = r0 + dr;
                int c = c0 + dc;
                if (r >= 0 && r < 8 && c >= 0 && c < 8) {
                    mask |= (1ULL << (r * 8 + c));
                }
            }
        }
        arr[sq] = mask;
    }
    return arr;
}

constexpr std::array<uint64_t, 64> NEIGHBOR_MASK = make_neighbor_masks();

constexpr std::array<uint64_t, 64> make_flip_neighbor_masks() noexcept {
    std::array<uint64_t, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        int r0 = sq >> 3;
        int c0 = sq & 7;
        uint64_t mask = 0ULL;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int r2 = r0 + 2 * dr;
                int c2 = c0 + 2 * dc;
                if (r2 >= 0 && r2 < 8 && c2 >= 0 && c2 < 8) {
                    mask |= (1ULL << ((r0 + dr) * 8 + (c0 + dc)));
                }
            }
        }
        arr[sq] = mask;
    }
    return arr;
}

constexpr std::array<uint64_t, 64> FLIP_NEIGHBOR_MASK = make_flip_neighbor_masks();

// Higher value = better move priority in shallow last-3/last-4 ordering
constexpr std::array<uint8_t, 64> SQUARE_VALUE = {
    100, 15, 70, 55, 55, 70, 15, 100,
     15,  5, 35, 35, 35, 35,  5,  15,
     70, 35, 65, 50, 50, 65, 35,  70,
     55, 35, 50, 60, 60, 50, 35,  55,
     55, 35, 50, 60, 60, 50, 35,  55,
     70, 35, 65, 50, 50, 65, 35,  70,
     15,  5, 35, 35, 35, 35,  5,  15,
    100, 15, 70, 55, 55, 70, 15, 100
};

/**
 * Aligned container using 2 MiB alignment + MADV_HUGEPAGE (Linux) when
 * byte_size >= 2 MiB, falling back automatically to 64-byte cacheline alignment.
 */
template <typename T>
class HugePageBuffer {
public:
    static constexpr size_t kHugeAlign  = (2u << 20); // 2 MiB
    static constexpr size_t kCacheAlign = 64u;

    HugePageBuffer() noexcept = default;

    explicit HugePageBuffer(size_t n) {
        resize(n);
    }

    HugePageBuffer(size_t n, const T& val) {
        assign(n, val);
    }

    HugePageBuffer(const HugePageBuffer& other) {
        static_assert(std::is_copy_constructible_v<T>, "HugePageBuffer<T> copy requires copyable T");
        if (other.size_ > 0) {
            allocate_raw(other.size_);
            if constexpr (std::is_trivially_copyable_v<T>) {
                std::memcpy(static_cast<void*>(data_), static_cast<const void*>(other.data_), other.size_ * sizeof(T));
            } else {
                for (size_t i = 0; i < other.size_; ++i) {
                    ::new (static_cast<void*>(data_ + i)) T(other.data_[i]);
                }
            }
        }
    }

    HugePageBuffer& operator=(const HugePageBuffer& other) {
        static_assert(std::is_copy_constructible_v<T>, "HugePageBuffer<T> copy requires copyable T");
        if (this == &other) return *this;
        HugePageBuffer tmp(other);
        swap(tmp);
        return *this;
    }

    HugePageBuffer(HugePageBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_), alloc_bytes_(other.alloc_bytes_), hugepage_(other.hugepage_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.alloc_bytes_ = 0;
        other.hugepage_ = false;
    }

    HugePageBuffer& operator=(HugePageBuffer&& other) noexcept {
        if (this == &other) return *this;
        clear();
        data_        = other.data_;
        size_        = other.size_;
        alloc_bytes_ = other.alloc_bytes_;
        hugepage_    = other.hugepage_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.alloc_bytes_ = 0;
        other.hugepage_ = false;
        return *this;
    }

    ~HugePageBuffer() noexcept {
        clear();
    }

    void swap(HugePageBuffer& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        std::swap(alloc_bytes_, other.alloc_bytes_);
        std::swap(hugepage_, other.hugepage_);
    }

    void clear() noexcept {
        if (data_ != nullptr) {
            if constexpr (!std::is_trivially_destructible_v<T>) {
                for (size_t i = 0; i < size_; ++i) {
                    data_[i].~T();
                }
            }
            std::free(data_);
        }
        data_        = nullptr;
        size_        = 0;
        alloc_bytes_ = 0;
        hugepage_    = false;
    }

    void resize(size_t n) {
        if (n == 0) {
            clear();
            return;
        }
        if (n == size_) return;

        size_t new_bytes = 0;
        bool new_hp = false;
        T* new_ptr = alloc_storage(n, new_bytes, new_hp);
        default_init(new_ptr, n);

        const size_t keep = std::min(size_, n);
        if (keep > 0) {
            if constexpr (std::is_trivially_copyable_v<T>) {
                std::memcpy(static_cast<void*>(new_ptr), static_cast<const void*>(data_), keep * sizeof(T));
            } else if constexpr (std::is_move_assignable_v<T>) {
                for (size_t i = 0; i < keep; ++i) {
                    new_ptr[i] = std::move(data_[i]);
                }
            } else if constexpr (std::is_copy_assignable_v<T>) {
                for (size_t i = 0; i < keep; ++i) {
                    new_ptr[i] = data_[i];
                }
            }
        }

        clear();
        data_        = new_ptr;
        size_        = n;
        alloc_bytes_ = new_bytes;
        hugepage_    = new_hp;
    }

    void assign(size_t n, const T& val) {
        clear();
        if (n == 0) return;
        allocate_raw(n);
        if constexpr (std::is_trivially_copy_constructible_v<T>) {
            for (size_t i = 0; i < n; ++i) {
                data_[i] = val;
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                ::new (static_cast<void*>(data_ + i)) T(val);
            }
        }
    }

    size_t   size()        const noexcept { return size_; }
    bool     empty()       const noexcept { return size_ == 0; }
    size_t   byte_size()   const noexcept { return size_ * sizeof(T); }
    size_t   alloc_bytes() const noexcept { return alloc_bytes_; }
    bool     is_hugepage() const noexcept { return hugepage_; }

    T*       data()       noexcept { return data_; }
    const T* data() const noexcept { return data_; }

    T&       operator[](size_t i)       noexcept { return data_[i]; }
    const T& operator[](size_t i) const noexcept { return data_[i]; }

    T*       begin()        noexcept { return data_; }
    T*       end()          noexcept { return data_ + size_; }
    const T* begin()  const noexcept { return data_; }
    const T* end()    const noexcept { return data_ + size_; }
    const T* cbegin() const noexcept { return data_; }
    const T* cend()   const noexcept { return data_ + size_; }

private:
    static T* alloc_storage(size_t n, size_t& out_bytes, bool& out_hp) {
        const size_t raw_bytes = n * sizeof(T);
        void* ptr = nullptr;
        out_hp = false;
        out_bytes = 0;
        if (raw_bytes >= kHugeAlign) {
            const size_t rounded = ((raw_bytes + kHugeAlign - 1u) / kHugeAlign) * kHugeAlign;
            if (::posix_memalign(&ptr, kHugeAlign, rounded) == 0 && ptr != nullptr) {
#ifdef __linux__
                (void)::madvise(ptr, rounded, MADV_HUGEPAGE);
#endif
                out_hp = true;
                out_bytes = rounded;
                return static_cast<T*>(ptr);
            }
            ptr = nullptr;
        }
        const size_t fallback_bytes = std::max<size_t>(raw_bytes, kCacheAlign);
        if (::posix_memalign(&ptr, kCacheAlign, fallback_bytes) != 0 || ptr == nullptr) {
            throw std::bad_alloc();
        }
        out_hp = false;
        out_bytes = fallback_bytes;
        return static_cast<T*>(ptr);
    }

    static void default_init(T* ptr, size_t n) {
        if constexpr (std::is_trivially_constructible_v<T> && std::is_trivially_destructible_v<T>) {
            std::memset(static_cast<void*>(ptr), 0, n * sizeof(T));
        } else {
            for (size_t i = 0; i < n; ++i) {
                ::new (static_cast<void*>(ptr + i)) T();
            }
        }
    }

    void allocate_raw(size_t n) {
        size_t bytes = 0;
        bool hp = false;
        data_ = alloc_storage(n, bytes, hp);
        size_ = n;
        alloc_bytes_ = bytes;
        hugepage_ = hp;
    }

    T*     data_        = nullptr;
    size_t size_        = 0;
    size_t alloc_bytes_ = 0;
    bool   hugepage_    = false;
};

} // namespace p2c
