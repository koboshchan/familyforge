#include "ff_gzip.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace ff {
namespace {

uint32_t crc32_compute(const uint8_t* data, size_t len) {
    static std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

struct BitWriter {
    std::vector<uint8_t>& out;
    uint64_t bitbuf = 0;
    int bitcnt = 0;

    void put_bits(uint32_t val, int nbits) {
        bitbuf |= (static_cast<uint64_t>(val) << bitcnt);
        bitcnt += nbits;
        while (bitcnt >= 8) {
            out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            bitbuf >>= 8;
            bitcnt -= 8;
        }
    }

    void put_huff_rev(uint32_t code_msb, int nbits) {
        uint32_t rev = 0;
        for (int i = 0; i < nbits; ++i) {
            rev = (rev << 1) | ((code_msb >> i) & 1u);
        }
        put_bits(rev, nbits);
    }

    void flush_byte() {
        if (bitcnt > 0) {
            out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            bitbuf = 0;
            bitcnt = 0;
        }
    }
};

void emit_fixed_lit(BitWriter& bw, int sym) {
    if (sym <= 143) {
        bw.put_huff_rev(0x30u + static_cast<uint32_t>(sym), 8);
    } else if (sym <= 255) {
        bw.put_huff_rev(0x190u + static_cast<uint32_t>(sym - 144), 9);
    } else if (sym <= 279) {
        bw.put_huff_rev(static_cast<uint32_t>(sym - 256), 7);
    } else {
        bw.put_huff_rev(0xC0u + static_cast<uint32_t>(sym - 280), 8);
    }
}

void emit_fixed_match(BitWriter& bw, int length, int dist) {
    static constexpr int LEN_BASE[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr int LEN_EXTRA[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr int DIST_BASE[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
        1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr int DIST_EXTRA[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };

    int lcode = 28;
    for (int i = 0; i < 28; ++i) {
        if (length < LEN_BASE[i + 1]) {
            lcode = i;
            break;
        }
    }
    emit_fixed_lit(bw, 257 + lcode);
    if (LEN_EXTRA[lcode] > 0) {
        bw.put_bits(static_cast<uint32_t>(length - LEN_BASE[lcode]), LEN_EXTRA[lcode]);
    }

    int dcode = 29;
    for (int i = 0; i < 29; ++i) {
        if (dist < DIST_BASE[i + 1]) {
            dcode = i;
            break;
        }
    }
    bw.put_huff_rev(static_cast<uint32_t>(dcode), 5);
    if (DIST_EXTRA[dcode] > 0) {
        bw.put_bits(static_cast<uint32_t>(dist - DIST_BASE[dcode]), DIST_EXTRA[dcode]);
    }
}

struct BitReader {
    const uint8_t* data;
    size_t len;
    size_t pos = 0;
    uint64_t bitbuf = 0;
    int bitcnt = 0;

    void ensure(int n) {
        while (bitcnt < n && pos < len) {
            bitbuf |= (static_cast<uint64_t>(data[pos++]) << bitcnt);
            bitcnt += 8;
        }
    }

    uint32_t peek(int n) {
        ensure(n);
        return static_cast<uint32_t>(bitbuf & ((1ull << n) - 1ull));
    }

    void drop(int n) {
        if (bitcnt < n) {
            throw std::runtime_error("gzip inflate: unexpected EOF");
        }
        bitbuf >>= n;
        bitcnt -= n;
    }

    uint32_t read_bits(int n) {
        if (n == 0) return 0;
        ensure(n);
        if (bitcnt < n) {
            throw std::runtime_error("gzip inflate: truncated bitstream");
        }
        uint32_t v = static_cast<uint32_t>(bitbuf & ((1ull << n) - 1ull));
        bitbuf >>= n;
        bitcnt -= n;
        return v;
    }

    void align_byte() {
        int skip = bitcnt & 7;
        drop(skip);
    }
};

struct HuffTable {
    static constexpr int MAX_BITS = 15;
    std::array<int, MAX_BITS + 1> count{};
    std::array<int, 320> symbols{};
    // Direct 9-bit lookup + slow fallback for >9 bits
    std::array<int32_t, 512> fast{};  // (len << 16) | sym, or -1

    void build(const int* lengths, int num_syms) {
        count.fill(0);
        fast.fill(-1);
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > 0) {
                if (lengths[i] > MAX_BITS) throw std::runtime_error("gzip inflate: invalid code length");
                count[lengths[i]]++;
            }
        }
        std::array<int, MAX_BITS + 1> offs{};
        int sum = 0;
        for (int b = 1; b <= MAX_BITS; ++b) {
            offs[b] = sum;
            sum += count[b];
        }
        std::array<int, MAX_BITS + 1> next_code{};
        int code = 0;
        for (int b = 1; b <= MAX_BITS; ++b) {
            code = (code + count[b - 1]) << 1;
            next_code[b] = code;
        }
        for (int sym = 0; sym < num_syms; ++sym) {
            int l = lengths[sym];
            if (l == 0) continue;
            symbols[offs[l]++] = sym;
            int c = next_code[l]++;
            if (l <= 9) {
                uint32_t rev = 0;
                for (int k = 0; k < l; ++k) rev = (rev << 1) | ((c >> k) & 1u);
                int step = 1 << l;
                for (int idx = static_cast<int>(rev); idx < 512; idx += step) {
                    fast[idx] = (l << 16) | sym;
                }
            }
        }
    }

    int decode(BitReader& br) const {
        br.ensure(MAX_BITS);
        uint32_t p9 = static_cast<uint32_t>(br.bitbuf & 511ull);
        int32_t f = fast[p9];
        if (f >= 0) {
            int l = f >> 16;
            if (br.bitcnt >= l) {
                br.bitbuf >>= l;
                br.bitcnt -= l;
                return f & 0xFFFF;
            }
        }
        int code = 0;
        int first = 0;
        int index = 0;
        for (int b = 1; b <= MAX_BITS; ++b) {
            code |= static_cast<int>(br.read_bits(1));
            int c = count[b];
            if (code - c < first) {
                return symbols[index + (code - first)];
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        throw std::runtime_error("gzip inflate: invalid Huffman code");
    }
};

}  // namespace

bool is_gzip_bytes(const uint8_t* data, size_t len) {
    return len >= 2 && data[0] == 0x1Fu && data[1] == 0x8Bu;
}

std::vector<uint8_t> gzip_compress(const uint8_t* data, size_t len) {
    std::vector<uint8_t> out;
    out.reserve(len / 2 + 64);
    // 10-byte RFC 1952 header
    const uint8_t hdr[10] = {0x1Fu, 0x8Bu, 0x08u, 0x00u, 0, 0, 0, 0, 0x04u, 0xFFu};
    out.insert(out.end(), hdr, hdr + 10);

    BitWriter bw{out};
    // Single final fixed-Huffman DEFLATE block (BFINAL=1, BTYPE=01)
    bw.put_bits(1u, 1);
    bw.put_bits(1u, 2);

    constexpr int HASH_BITS = 14;
    constexpr int HASH_SIZE = 1 << HASH_BITS;
    std::vector<int32_t> head(HASH_SIZE, -1);
    std::vector<int32_t> prev(32768, -1);

    auto hash4 = [&](size_t p) -> uint32_t {
        uint32_t v;
        std::memcpy(&v, data + p, 4);
        return (v * 2654435761u) >> (32 - HASH_BITS);
    };

    size_t i = 0;
    while (i < len) {
        int best_len = 0;
        int best_dist = 0;
        if (i + 4 <= len) {
            uint32_t h = hash4(i);
            int32_t cand = head[h];
            head[h] = static_cast<int32_t>(i);
            prev[i & 32767] = cand;

            int chain = 0;
            while (cand >= 0 && (i - static_cast<size_t>(cand)) <= 32768 && chain < 16) {
                ++chain;
                size_t cpos = static_cast<size_t>(cand);
                if (data[cpos + best_len] == data[i + best_len] &&
                    std::memcmp(data + cpos, data + i, 3) == 0) {
                    int max_l = static_cast<int>(std::min<size_t>(258, len - i));
                    int l = 3;
                    while (l < max_l && data[cpos + l] == data[i + l]) ++l;
                    if (l > best_len) {
                        best_len = l;
                        best_dist = static_cast<int>(i - cpos);
                        if (l >= 128 || l == max_l) break;
                    }
                }
                cand = prev[cpos & 32767];
            }
        }
        if (best_len >= 4) {
            emit_fixed_match(bw, best_len, best_dist);
            for (int k = 1; k < best_len; ++k) {
                size_t p = i + static_cast<size_t>(k);
                if (p + 4 <= len) {
                    uint32_t h = hash4(p);
                    prev[p & 32767] = head[h];
                    head[h] = static_cast<int32_t>(p);
                }
            }
            i += static_cast<size_t>(best_len);
        } else {
            emit_fixed_lit(bw, data[i]);
            ++i;
        }
    }

    emit_fixed_lit(bw, 256);  // End-of-block
    bw.flush_byte();

    uint32_t crc = crc32_compute(data, len);
    uint32_t isize = static_cast<uint32_t>(len & 0xFFFFFFFFull);
    for (int k = 0; k < 4; ++k) out.push_back(static_cast<uint8_t>((crc >> (8 * k)) & 0xFFu));
    for (int k = 0; k < 4; ++k) out.push_back(static_cast<uint8_t>((isize >> (8 * k)) & 0xFFu));
    return out;
}

std::vector<uint8_t> gzip_decompress(const uint8_t* data, size_t len, size_t limit) {
    if (len < 18 || data[0] != 0x1Fu || data[1] != 0x8Bu || data[2] != 0x08u) {
        throw std::runtime_error("gzip decompress: invalid header");
    }
    uint8_t flg = data[3];
    size_t pos = 10;
    if (flg & 0x04u) {  // FEXTRA
        if (pos + 2 > len) throw std::runtime_error("gzip: truncated FEXTRA");
        uint16_t xlen = static_cast<uint16_t>(data[pos] | (data[pos + 1] << 8));
        pos += 2 + xlen;
    }
    if (flg & 0x08u) {  // FNAME
        while (pos < len && data[pos] != 0) ++pos;
        ++pos;
    }
    if (flg & 0x10u) {  // FCOMMENT
        while (pos < len && data[pos] != 0) ++pos;
        ++pos;
    }
    if (flg & 0x02u) pos += 2;  // FHCRC
    if (pos + 8 > len) throw std::runtime_error("gzip: truncated body");

    static constexpr int LEN_BASE[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr int LEN_EXTRA[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr int DIST_BASE[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
        1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr int DIST_EXTRA[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static constexpr int CL_ORDER[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    uint32_t expected_isize = static_cast<uint32_t>(data[len - 4]) |
                              (static_cast<uint32_t>(data[len - 3]) << 8) |
                              (static_cast<uint32_t>(data[len - 2]) << 16) |
                              (static_cast<uint32_t>(data[len - 1]) << 24);
    std::vector<uint8_t> out;
    if (expected_isize > limit) throw std::runtime_error("gzip: output too large");
    out.reserve(std::min<size_t>(expected_isize ? expected_isize : 4096, 32 * 1024 * 1024));

    BitReader br{data + pos, len - pos};
    bool bfinal = false;
    while (!bfinal) {
        bfinal = br.read_bits(1) != 0;
        uint32_t btype = br.read_bits(2);
        if (btype == 0) {
            br.align_byte();
            uint32_t blen = br.read_bits(16);
            uint32_t nlen = br.read_bits(16);
            if ((blen ^ 0xFFFFu) != nlen) throw std::runtime_error("gzip: stored block LEN mismatch");
            if (blen > limit - out.size()) throw std::runtime_error("gzip: output too large");
            for (uint32_t i = 0; i < blen; ++i) {
                out.push_back(static_cast<uint8_t>(br.read_bits(8)));
            }
        } else if (btype == 1 || btype == 2) {
            HuffTable lit_tab, dist_tab;
            if (btype == 1) {
                int ll[288], dl[32];
                for (int i = 0; i <= 143; ++i) ll[i] = 8;
                for (int i = 144; i <= 255; ++i) ll[i] = 9;
                for (int i = 256; i <= 279; ++i) ll[i] = 7;
                for (int i = 280; i <= 287; ++i) ll[i] = 8;
                for (int i = 0; i < 32; ++i) dl[i] = 5;
                lit_tab.build(ll, 288);
                dist_tab.build(dl, 32);
            } else {
                int hlit = static_cast<int>(br.read_bits(5)) + 257;
                int hdist = static_cast<int>(br.read_bits(5)) + 1;
                int hclen = static_cast<int>(br.read_bits(4)) + 4;
                int cl_lens[19] = {0};
                for (int i = 0; i < hclen; ++i) {
                    cl_lens[CL_ORDER[i]] = static_cast<int>(br.read_bits(3));
                }
                HuffTable cl_tab;
                cl_tab.build(cl_lens, 19);
                int all_lens[320] = {0};
                int idx = 0;
                int total = hlit + hdist;
                while (idx < total) {
                    int s = cl_tab.decode(br);
                    if (s < 16) {
                        all_lens[idx++] = s;
                    } else if (s == 16) {
                        if (idx == 0) throw std::runtime_error("gzip: invalid repeat 16");
                        int rep = static_cast<int>(br.read_bits(2)) + 3;
                        int prev_l = all_lens[idx - 1];
                        while (rep-- > 0 && idx < total) all_lens[idx++] = prev_l;
                    } else if (s == 17) {
                        int rep = static_cast<int>(br.read_bits(3)) + 3;
                        while (rep-- > 0 && idx < total) all_lens[idx++] = 0;
                    } else {
                        int rep = static_cast<int>(br.read_bits(7)) + 11;
                        while (rep-- > 0 && idx < total) all_lens[idx++] = 0;
                    }
                }
                lit_tab.build(all_lens, hlit);
                dist_tab.build(all_lens + hlit, hdist);
            }

            while (true) {
                int sym = lit_tab.decode(br);
                if (sym < 256) {
                    if (out.size() == limit) throw std::runtime_error("gzip: output too large");
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    int lc = sym - 257;
                    if (lc < 0 || lc >= 29) throw std::runtime_error("gzip: invalid length symbol");
                    int match_len = LEN_BASE[lc] + static_cast<int>(br.read_bits(LEN_EXTRA[lc]));
                    int dc = dist_tab.decode(br);
                    if (dc < 0 || dc >= 30) throw std::runtime_error("gzip: invalid dist symbol");
                    size_t dist = static_cast<size_t>(DIST_BASE[dc] + static_cast<int>(br.read_bits(DIST_EXTRA[dc])));
                    if (dist == 0 || dist > out.size()) throw std::runtime_error("gzip: distance out of bounds");
                    if (static_cast<size_t>(match_len) > limit - out.size()) throw std::runtime_error("gzip: output too large");
                    for (int k = 0; k < match_len; ++k) {
                        out.push_back(out[out.size() - dist]);
                    }
                }
            }
        } else {
            throw std::runtime_error("gzip: invalid block type 3");
        }
    }

    br.align_byte();
    uint32_t expected_crc = br.read_bits(32);
    uint32_t isize = br.read_bits(32);
    uint32_t got_crc = crc32_compute(out.data(), out.size());
    if (got_crc != expected_crc || static_cast<uint32_t>(out.size() & 0xFFFFFFFFull) != isize) {
        throw std::runtime_error("gzip: CRC32 or ISIZE mismatch");
    }
    return out;
}

}  // namespace ff
