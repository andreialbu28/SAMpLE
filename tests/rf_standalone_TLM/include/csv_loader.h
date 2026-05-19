#ifndef CSV_LOADER_H
#define CSV_LOADER_H

/******************************************************************************
 * @file    csv_loader.h
 * @brief   Tiny header-only CSV reader for the test set.
 *
 * The test_set.csv produced by train_rf.py has the layout:
 *   temp_outdoor,humidity,wind_speed,solar_rad,rainfall,
 *   zone2_power,zone3_power,
 *   hour_sin,hour_cos,dow_sin,dow_cos,
 *   zone1_power
 *
 * The header is mandatory; we look up columns by name so we are
 * resilient to column-order changes.
 *
 * No third-party CSV library is used: this format is well-formed
 * (comma separator, no quoted fields, no embedded commas), so a
 * straight std::getline parser is the simplest correct solution.
 *****************************************************************************/

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct TestSample
{
    std::vector<double> features;     // ordered to match FEATURE_COLS
    double              ground_truth; // zone1_power
};

class CSVLoader
{
public:
    /**
     * @brief Load the test CSV. Throws std::runtime_error on any failure.
     *
     * @param path           CSV file path
     * @param feature_names  Ordered list of feature column names (length F).
     *                       Each returned sample.features will follow this order.
     * @param target_name    Name of the ground-truth column (e.g. "zone1_power")
     */
    static std::vector<TestSample> load(
        const std::string&              path,
        const std::vector<std::string>& feature_names,
        const std::string&              target_name)
    {
        std::ifstream fh(path);
        if (!fh.is_open())
            throw std::runtime_error("CSVLoader: cannot open " + path);

        // -- header --
        std::string header_line;
        if (!std::getline(fh, header_line))
            throw std::runtime_error("CSVLoader: empty file " + path);

        const std::vector<std::string> header = split(header_line, ',');

        std::vector<int> feat_idx(feature_names.size(), -1);
        for (size_t f = 0; f < feature_names.size(); ++f)
        {
            for (size_t c = 0; c < header.size(); ++c)
            {
                if (header[c] == feature_names[f])
                { feat_idx[f] = static_cast<int>(c); break; }
            }
            if (feat_idx[f] < 0)
                throw std::runtime_error(
                    "CSVLoader: missing column '" + feature_names[f] +
                    "' in " + path);
        }

        int target_idx = -1;
        for (size_t c = 0; c < header.size(); ++c)
            if (header[c] == target_name) { target_idx = static_cast<int>(c); break; }
        if (target_idx < 0)
            throw std::runtime_error(
                "CSVLoader: missing target column '" + target_name + "'");

        // -- rows --
        std::vector<TestSample> rows;
        std::string line;
        size_t line_no = 1;
        while (std::getline(fh, line))
        {
            ++line_no;
            if (line.empty()) continue;

            const auto cells = split(line, ',');
            if (cells.size() != header.size())
            {
                std::cerr << "[CSVLoader] line " << line_no
                          << ": " << cells.size() << " cells (expected "
                          << header.size() << ") — skipping\n";
                continue;
            }

            TestSample s;
            s.features.reserve(feature_names.size());
            for (int idx : feat_idx)
                s.features.push_back(parse_double(cells[idx]));
            s.ground_truth = parse_double(cells[target_idx]);
            rows.push_back(std::move(s));
        }

        std::cout << "[CSVLoader] loaded " << rows.size() << " rows from "
                  << path << "\n";
        return rows;
    }

private:
    static std::vector<std::string> split(const std::string& s, char sep)
    {
        std::vector<std::string> out;
        std::string token;
        std::istringstream is(s);
        while (std::getline(is, token, sep))
        {
            // trim trailing \r (Windows line endings)
            while (!token.empty() && (token.back() == '\r' ||
                                      token.back() == ' '))
                token.pop_back();
            out.push_back(token);
        }
        return out;
    }

    static double parse_double(const std::string& s)
    {
        try { return std::stod(s); }
        catch (...) { return 0.0; }
    }
};

#endif // CSV_LOADER_H
