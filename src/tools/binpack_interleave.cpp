// SPDX-License-Identifier: AGPL-3.0-or-later
// minimice_binpack_interleave write <seed> <out> <in>...
// minimice_binpack_interleave verify <out> <in>...
//
// write: copies every block of the input .binpack files into one output file, in a random block
// order fixed by <seed>. A trainer that reads its files front to back (bullet's binpack loader
// does) then sees all inputs mixed over the whole run instead of one file after another. Blocks
// are self-contained (a chain never crosses a block), so a block order change keeps every
// position, move, score and result. The output must not exist yet.
//
// verify: checks that <out> holds exactly the blocks of the inputs, each once, in any order:
// equal block count, equal total size, and an equal multiset of block contents (compared by
// sorted 64-bit hashes of header plus payload, read independently from the inputs and the
// output). Prints "verify OK" or fails.
//
// Any I/O or format error is fatal and names the file.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "data/binpack.h"

namespace {

int fail_critical(const std::string& reason) {
    std::cout << "info string CRITICAL ERROR binpack_interleave: " << reason << '\n';
    std::cout.flush();
    return 1;
}

// FNV-1a over 64 bits, then a final mix: enough to tell blocks apart; not a security hash.
std::uint64_t hash_bytes(const std::uint8_t* data, std::size_t size, std::uint64_t h) {
    for (std::size_t i = 0; i < size; ++i) {
        h ^= data[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

std::uint64_t block_hash(const std::uint8_t* header, const std::vector<std::uint8_t>& payload) {
    std::uint64_t h = 0xCBF29CE484222325ULL;
    h = hash_bytes(header, mm::data::kBinpackBlockHeaderSize, h);
    h = hash_bytes(payload.data(), payload.size(), h);
    h ^= h >> 33U;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33U;
    return h;
}

void make_header(std::uint32_t payload_size, std::uint8_t* header) {
    for (std::size_t i = 0; i < mm::data::kBinpackMagic.size(); ++i) {
        header[i] = static_cast<std::uint8_t>(mm::data::kBinpackMagic[i]);
    }
    header[4] = static_cast<std::uint8_t>(payload_size & 0xFFU);
    header[5] = static_cast<std::uint8_t>((payload_size >> 8U) & 0xFFU);
    header[6] = static_cast<std::uint8_t>((payload_size >> 16U) & 0xFFU);
    header[7] = static_cast<std::uint8_t>((payload_size >> 24U) & 0xFFU);
}

struct Source {
    mm::data::BinpackFile file;
    mm::data::BinpackBlockReader reader;
};

struct Pick {
    std::uint32_t source = 0;
    std::uint32_t block = 0;
};

// Opens every input and indexes its blocks. Returns false (after printing) on any error.
bool open_sources(const std::vector<std::string>& paths, std::vector<Source>& sources) {
    for (const std::string& path : paths) {
        auto file = mm::data::BinpackFile::open(path);
        if (!file) {
            fail_critical(file.error());
            return false;
        }
        auto reader = mm::data::BinpackBlockReader::open(path);
        if (!reader) {
            fail_critical(reader.error());
            return false;
        }
        std::cout << "input " << path << ": " << file.value().blocks().size() << " blocks, "
                  << file.value().size_bytes() << " bytes\n";
        sources.push_back(Source{std::move(file).value(), std::move(reader).value()});
    }
    return true;
}

int run_write(std::uint64_t seed, const std::string& out_path, const std::vector<std::string>& in) {
    {
        std::ifstream exists(out_path, std::ios::binary);
        if (exists) return fail_critical("output already exists: " + out_path);
    }
    std::vector<Source> sources;
    if (!open_sources(in, sources)) return 1;

    std::vector<Pick> order;
    std::uint64_t total_bytes = 0;
    for (std::uint32_t s = 0; s < sources.size(); ++s) {
        const auto& blocks = sources[s].file.blocks();
        for (std::uint32_t b = 0; b < blocks.size(); ++b) order.push_back(Pick{s, b});
        total_bytes += sources[s].file.size_bytes();
    }
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    std::cout << "writing " << order.size() << " blocks, " << total_bytes << " bytes, seed " << seed
              << '\n';
    std::cout.flush();

    std::ofstream out(out_path, std::ios::binary);
    if (!out) return fail_critical("cannot create " + out_path);
    std::vector<std::uint8_t> payload;
    std::uint8_t header[mm::data::kBinpackBlockHeaderSize];
    std::uint64_t written = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        Source& src = sources[order[i].source];
        const mm::data::BinpackBlockRef& ref = src.file.blocks()[order[i].block];
        auto read = src.reader.read_block(ref, payload);
        if (!read) return fail_critical(read.error());
        if (payload.size() != ref.payload_size) {
            return fail_critical("short block read in " + src.file.path() + " at offset " +
                                 std::to_string(ref.offset));
        }
        make_header(ref.payload_size, header);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
        if (!out) return fail_critical("write failed on " + out_path + " (disk full?)");
        written += sizeof(header) + payload.size();
        if ((i + 1) % 5000 == 0) {
            std::cout << "  " << (i + 1) << " / " << order.size() << " blocks\n";
            std::cout.flush();
        }
    }
    out.close();
    if (!out) return fail_critical("closing " + out_path + " failed");
    if (written != total_bytes) {
        return fail_critical("wrote " + std::to_string(written) + " bytes, inputs hold " +
                             std::to_string(total_bytes));
    }
    std::cout << "done: " << written << " bytes\n";
    return 0;
}

// Hashes every block of one file, reading it front to back.
bool hash_file(const mm::data::BinpackFile& file, std::vector<std::uint64_t>& hashes) {
    auto reader = mm::data::BinpackBlockReader::open(file.path());
    if (!reader) {
        fail_critical(reader.error());
        return false;
    }
    std::vector<std::uint8_t> payload;
    std::uint8_t header[mm::data::kBinpackBlockHeaderSize];
    for (const auto& ref : file.blocks()) {
        auto read = reader.value().read_block(ref, payload);
        if (!read) {
            fail_critical(read.error());
            return false;
        }
        make_header(ref.payload_size, header);
        hashes.push_back(block_hash(header, payload));
    }
    return true;
}

int run_verify(const std::string& out_path, const std::vector<std::string>& in) {
    std::vector<std::uint64_t> in_hashes;
    std::uint64_t in_bytes = 0;
    for (const std::string& path : in) {
        auto file = mm::data::BinpackFile::open(path);
        if (!file) return fail_critical(file.error());
        in_bytes += file.value().size_bytes();
        if (!hash_file(file.value(), in_hashes)) return 1;
        std::cout << "hashed input " << path << '\n';
        std::cout.flush();
    }
    auto out = mm::data::BinpackFile::open(out_path);
    if (!out) return fail_critical(out.error());
    std::vector<std::uint64_t> out_hashes;
    if (!hash_file(out.value(), out_hashes)) return 1;
    std::cout << "inputs: " << in_hashes.size() << " blocks, " << in_bytes << " bytes\n"
              << "output: " << out_hashes.size() << " blocks, " << out.value().size_bytes()
              << " bytes\n";
    if (in_hashes.size() != out_hashes.size()) return fail_critical("block counts differ");
    if (in_bytes != out.value().size_bytes()) return fail_critical("sizes differ");
    std::sort(in_hashes.begin(), in_hashes.end());
    std::sort(out_hashes.begin(), out_hashes.end());
    if (in_hashes != out_hashes) return fail_critical("block contents differ");
    std::cout << "verify OK\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string usage =
        "usage: minimice_binpack_interleave write <seed> <out> <in>... | verify <out> <in>...";
    if (argc < 2) return fail_critical(usage);
    const std::string mode = argv[1];
    if (mode == "write" && argc >= 5) {
        char* end = nullptr;
        const unsigned long long seed = std::strtoull(argv[2], &end, 10);
        if (end == argv[2] || *end != '\0') return fail_critical("bad seed: " + std::string(argv[2]));
        return run_write(seed, argv[3], std::vector<std::string>(argv + 4, argv + argc));
    }
    if (mode == "verify" && argc >= 4) {
        return run_verify(argv[2], std::vector<std::string>(argv + 3, argv + argc));
    }
    return fail_critical(usage);
}
