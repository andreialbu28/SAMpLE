/**
 * sample_sim — run any SAMpLE configuration in the reference testbench
 * (CsvSource → MLModule → CsvLogger).
 *
 *   sample_sim --config sim.json
 *   sample_sim --config sim.json --set model.type=hedge --set model.params.eta=0.8
 *   sample_sim --list
 */

#include <sample/sample.h>

#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static void usage(const char* prog)
{
    std::cout
        << "usage: " << prog << " --config FILE [--set section.key=value ...]\n\n"
        << "  --config FILE   SAMpLE JSON configuration (model, dataset, simulation, validation, debug)\n"
        << "  --set K=V       override one key, e.g. --set model.type=gp --set simulation.max_samples=500\n"
        << "                  (V is parsed as JSON when possible, otherwise taken as a string)\n"
        << "  --list          list the available backends and online learners\n"
        << "  -h, --help      this help\n";
}

int sc_main(int argc, char* argv[])
{
    std::string config_path;
    std::vector<std::string> overrides;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--config" || a == "--set") && i + 1 >= argc) { usage(argv[0]); return 2; }
        if (a == "--config")      config_path = argv[++i];
        else if (a == "--set")    overrides.push_back(argv[++i]);
        else if (a == "--list") {
            sample::register_builtin_backends();
            std::cout << "backends:";
            for (const auto& b : sample::BackendRegistry::instance().names()) std::cout << " " << b;
            std::cout << "\nonline learners (model.type):";
            for (const auto& t : sample::online::LearnerRegistry::instance().types()) std::cout << " " << t;
            std::cout << "\n";
            return 0;
        }
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::cerr << "unknown argument: " << a << "\n"; usage(argv[0]); return 2; }
    }
    if (config_path.empty()) { usage(argv[0]); return 2; }

    try {
        const sample::Config cfg = sample::Config::load(config_path, overrides);
        std::cout << "[sample] config " << config_path << "\n";
        cfg.print();
        sample::Testbench tb(cfg);
        return tb.run();
    } catch (const std::exception& e) {
        std::cerr << "[sample] ERROR: " << e.what() << "\n";
        return 1;
    }
}
