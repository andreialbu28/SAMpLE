#ifndef SAMPLE_TDF_CSV_LOGGER_H
#define SAMPLE_TDF_CSV_LOGGER_H

/**
 * @file  csv_logger.h
 * @brief TDF sink writing one CSV line per activation.
 *
 * Columns: t_sec, tick, predicted, actual_<target>, abs_error, status
 * status:  warmup   – the model is not ready yet
 *          ok       – valid prediction
 *          rejected – ready, but outside the `validation` criteria
 *          forecast – ready, no ground truth available
 */

#include <systemc-ams.h>
#include <sys/stat.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace sample {

class CsvLogger : public sca_tdf::sca_module
{
public:
    sca_tdf::sca_in<double> prediction;
    sca_tdf::sca_in<double> ground_truth;
    sca_tdf::sca_in<bool>   ready;
    sca_tdf::sca_in<bool>   valid;

    CsvLogger(sc_core::sc_module_name nm, const std::string& path, const std::string& target_name)
        : sca_tdf::sca_module(nm), prediction("prediction"), ground_truth("ground_truth"),
          ready("ready"), valid("valid"), out_(open(path))
    {
        out_ << "t_sec,tick,predicted,actual_" << (target_name.empty() ? "target" : target_name)
             << ",abs_error,status\n" << std::setprecision(10);
    }

protected:
    void processing() override
    {
        const double p = prediction.read(), y = ground_truth.read();
        const bool   r = ready.read();
        const bool   has_truth = std::isfinite(y);
        out_ << get_time().to_seconds() << "," << tick_++ << "," << p << ",";
        if (has_truth) out_ << y;
        out_ << "," << (r && has_truth ? std::abs(p - y) : 0.0) << ","
             << (!r ? "warmup" : !has_truth ? "forecast" : valid.read() ? "ok" : "rejected") << "\n";
    }

    void end_of_simulation() override { out_.flush(); }

private:
    static std::ofstream open(const std::string& path)
    {
        ensure_parent_dir(path);
        std::ofstream f(path);
        if (!f) throw std::runtime_error("CsvLogger: cannot write " + path);
        return f;
    }

    static void ensure_parent_dir(const std::string& file)
    {
        for (std::size_t pos = file.find('/', 1); pos != std::string::npos; pos = file.find('/', pos + 1))
            ::mkdir(file.substr(0, pos).c_str(), 0755);
    }

    std::ofstream out_;
    std::size_t   tick_ = 0;
};

} // namespace sample

#endif // SAMPLE_TDF_CSV_LOGGER_H
