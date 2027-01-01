#include "voxstreamkit/mlx.hpp"

#include <iostream>
#include <stdexcept>

using namespace voxstreamkit;

int main(int argc, char** argv) try {
    if (argc != 4 && argc != 5) {
        std::cerr << "Usage: vox-translate INT4_DIRECTORY SOURCE TARGET [--context] < lines.txt\n";
        return 2;
    }
    if (argc == 5 && std::string_view(argv[4]) != "--context")
        throw std::invalid_argument("Expected --context");
    configure_mlx(128, 0);
    auto translator = mlx_translator(argv[1], argv[2]);
    std::string line;
    unsigned line_number = 0;
    std::optional<Context> context;
    while (std::getline(std::cin, line)) {
        ++line_number;
        if (line.empty()) {
            context.reset();
            std::cout << '\n';
            continue;
        }
        auto result = translator->translate(line, argv[3], context);
        std::cout << result << '\n' << std::flush;
        if (translator->last_status() == TranslationStatus::needs_review) {
            context.reset();
            std::cerr << "Line " << line_number << " needs fact review\n";
        } else if (argc == 5)
            context = Context{line, result};
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
