#include "rc_contract.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("usage: rc_timeline HISTOGRAMS.f32 FLAGS.txt");
        std::ifstream input(argv[1],std::ios::binary|std::ios::ate);
        const auto size = input.tellg();
        if (!input || size <= 0 || size % sizeof(state_aware::rc::Histogram) != 0)
            throw std::invalid_argument("invalid histogram byte count");
        std::vector<state_aware::rc::Histogram> histograms(size_t(size)/sizeof(state_aware::rc::Histogram));
        input.seekg(0);
        if (!input.read(reinterpret_cast<char*>(histograms.data()),size))
            throw std::runtime_error("cannot read histograms");
        const auto flags = state_aware::rc::timeline(histograms);
        std::ofstream output(argv[2]);
        if (!output) throw std::invalid_argument("cannot open flags output");
        for (const auto& flag : flags) output << flag.cut << ' ' << flag.flash << '\n';
        if (!output) throw std::runtime_error("timeline write failed");
        std::cout << "timeline frames=" << flags.size() << " TV threshold=0.35 return_frames=3\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
