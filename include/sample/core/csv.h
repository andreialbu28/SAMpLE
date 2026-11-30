#ifndef SAMPLE_CORE_CSV_H
#define SAMPLE_CORE_CSV_H

/**
 * @file  csv.h
 * @brief Loads the named feature columns and the target column of a CSV file.
 */

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sample {

struct Sample
{
    std::vector<double> features;   ///< in the order of the requested feature names
    double              target = std::numeric_limits<double>::quiet_NaN();
};

class CsvReader
{
public:
    /**
     * Read every row of `path`. Throws if the file or a requested column is
     * missing. An empty `target` reads features only (target stays NaN);
     * empty or non-numeric cells become NaN.
     */
    static std::vector<Sample> load(const std::string& path,
                                    const std::vector<std::string>& feature_names,
                                    const std::string& target,
                                    long max_rows = -1)
    {
        std::ifstream fh(path);
        if (!fh) throw std::runtime_error("CsvReader: cannot open " + path);

        std::string line;
        if (!std::getline(fh, line)) throw std::runtime_error("CsvReader: empty file " + path);
        const std::vector<std::string> header = split(line);

        std::vector<std::size_t> idx;
        for (const auto& name : feature_names) idx.push_back(column(header, name, path));
        const bool has_target = !target.empty();
        const std::size_t t_idx = has_target ? column(header, target, path) : 0;

        std::vector<Sample> rows;
        std::size_t line_no = 1;
        while (std::getline(fh, line) && (max_rows < 0 || static_cast<long>(rows.size()) < max_rows)) {
            ++line_no;
            if (line.empty() || line == "\r") continue;
            const std::vector<std::string> cells = split(line);
            if (cells.size() != header.size()) {
                std::cerr << "[CsvReader] " << path << ":" << line_no << ": " << cells.size()
                          << " cells, expected " << header.size() << " — row skipped\n";
                continue;
            }
            Sample s;
            s.features.reserve(idx.size());
            for (std::size_t i : idx) s.features.push_back(number(cells[i]));
            if (has_target) s.target = number(cells[t_idx]);
            rows.push_back(std::move(s));
        }
        return rows;
    }

private:
    static std::size_t column(const std::vector<std::string>& header,
                              const std::string& name, const std::string& path)
    {
        for (std::size_t c = 0; c < header.size(); ++c)
            if (header[c] == name) return c;
        throw std::runtime_error("CsvReader: column '" + name + "' not found in " + path);
    }

    static std::vector<std::string> split(const std::string& s)
    {
        std::vector<std::string> out;
        std::string cell;
        std::istringstream is(s);
        while (std::getline(is, cell, ',')) {
            while (!cell.empty() && (cell.back() == '\r' || cell.back() == ' ')) cell.pop_back();
            if (cell.size() >= 2 && cell.front() == '"' && cell.back() == '"')
                cell = cell.substr(1, cell.size() - 2);
            out.push_back(cell);
        }
        if (!s.empty() && s.back() == ',') out.emplace_back();
        return out;
    }

    static double number(const std::string& s)
    {
        if (s.empty()) return std::numeric_limits<double>::quiet_NaN();
        char* end = nullptr;
        const double v = std::strtod(s.c_str(), &end);
        return end == s.c_str() ? std::numeric_limits<double>::quiet_NaN() : v;
    }
};

} // namespace sample

#endif // SAMPLE_CORE_CSV_H
