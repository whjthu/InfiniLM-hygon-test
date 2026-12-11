#include "flash_checkpoint.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace infinilm::models::glm5_next;

int main(int argc, char **argv) {
    try {
        if (argc != 2 && argc != 3) {
            throw std::invalid_argument("Usage: checkpoint_probe <config.json | checkpoint-directory> [stages]");
        }
        const std::filesystem::path source(argv[1]);
        const bool validate_files = std::filesystem::is_directory(source);
        const auto config = load_config(validate_files ? source / "config.json" : source);
        const auto stages = argc == 3 ? std::stoul(argv[2]) : 16;
        if (!stages || stages > config.attention.size()) {
            throw std::invalid_argument("Expected a positive stage count up to the number of Flash layers");
        }
        const auto base = config.attention.size() / stages;
        const auto remainder = config.attention.size() % stages;
        std::uint64_t bytes = 0;
        std::size_t tensors = 0;
        for (std::size_t rank = 0, begin = 0; rank < stages; ++rank) {
            const auto end = begin + base + (rank < remainder);
            const auto specs = stage_parameters(config, begin, end, rank == 0, rank + 1 == stages);
            std::uint64_t total = 0;
            for (const auto &spec : specs) {
                total += spec.bytes();
            }
            if (validate_files) {
                const auto slices = FlashCheckpoint(source).validate(specs);
                for (std::size_t i = 0; i < slices.size(); ++i) {
                    if (slices[i].bytes != specs[i].bytes()) {
                        throw std::logic_error("Flash stage differs from its checkpoint plan");
                    }
                }
            }
            std::cout << "stage=" << rank << " layers=" << begin << ':' << end
                      << " tensors=" << specs.size() << " bytes=" << total << '\n';
            tensors += specs.size();
            bytes += total;
            begin = end;
        }
        std::cout << "tensors=" << tensors << " bytes=" << bytes
                  << " verified_safetensors=" << (validate_files ? "yes" : "no") << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
