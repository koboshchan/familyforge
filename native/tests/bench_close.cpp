#include "ff_cert.hpp"
#include "ff_close_cpu.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: ff_close_bench baseline.csv output_prefix scale n [n ...]\n";
        return 2;
    }
    using Clock = std::chrono::steady_clock;
    auto bank = ff::load_main_merged_csv(argv[1]);
    double scale = std::stod(argv[3]);
    std::cout << "n,scale,close_sec,cert_sec,closed_L,cert_L,safety_factor\n";
    for (int i = 4; i < argc; ++i) {
        int n = std::stoi(argv[i]);
        auto p = ff::center_box(bank.layouts.at(n)).first;
        for (auto& s : p) {
            s.x *= scale;
            s.y *= scale;
        }
        auto start = Clock::now();
        auto cl = ff::hybrid_close_candidate_cpp(p, bank.sides.at(n), 0.020, 20, 8, 105, 32.0);
        auto mid = Clock::now();
        // Force CSV emission even for non-winners. The reference used by the solver is unchanged.
        auto cert = ff::certify_single_candidate_native(n, cl.p_best, cl.L_best + 1.0);
        auto end = Clock::now();
        if (!cert.certified || cert.csv_text.empty()) {
            std::cerr << "Native certification failed for n=" << n << "\n";
            return 1;
        }
        std::ofstream file(std::string(argv[2]) + "-" + std::to_string(n) + ".csv", std::ios::binary);
        file << cert.csv_text;
        file.close();
        if (!file) return 1;
        std::cout << n << ',' << scale << ',' << std::chrono::duration<double>(mid - start).count()
                  << ',' << std::chrono::duration<double>(end - mid).count() << ','
                  << std::setprecision(17) << cl.L_best << ',' << cert.L_literal << ','
                  << cert.safety_factor << std::setprecision(7) << std::endl;
    }
}
