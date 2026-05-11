#ifndef CSV_LOADER_H
#define CSV_LOADER_H

/******************************************************************************
 * @file    csv_loader.h
 * @brief   Tiny header-only CSV reader for the test set.
 *
 * The test_set.csv produced by train_lstm.py has the layout:
 *   voltage_V, current_A, power_W, status_at_work
 *
 * status_at_work is BOTH a feature column AND a prediction target.
 * It appears once in the CSV; the loader returns it under both
 * `features[3]` (so it can be fed into the LSTM input window) and
 * `truth_status` (so the sink can compute classification metrics).
 *
 * Note: power_W also doubles as a feature (window input) and a target
 * (one-step-ahead prediction). The loader exposes it via both
 * `features[2]` and `truth_power`. The C++ side only ever uses the
 * value at row N+1 as the "ground truth" for the prediction made from
 * the window ending at row N.
 *
 * Why a hand-rolled parser:
 * The trainer normalises the CSV (no quoted fields, ASCII decimals,
 * single comma separator). A straight std::getline parser is the
 * simplest correct solution.
 *****************************************************************************/

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct TestSample
{
    std::vector<double> features;       // ordered to match FEATURE_COLS
    double              truth_power;    // power_W
    double              truth_status;   // status_at_work (0.0 or 1.0)
};

class CSVLoader
{
public:
    /**
     * @brief Load the test CSV. Throws std::runtime_error on failure.
     *
     * @param path           CSV file path
     * @param feature_names  Ordered list of feature column names.
     * @param target_power   Name of the power-target column (e.g. "power_W")
     * @param target_status  Name of the status-target column (e.g. "status_at_work")
     */
    static std::vector<TestSample> load(
        const std::string&              path,
        const std::vector<std::string>& feature_names,
        const std::string&              target_power,
        const std::string&              target_status)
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

        const int p_idx = find_col(header, target_power);
        const int s_idx = find_col(header, target_status);
        if (p_idx < 0)
            throw std::runtime_error(
                "CSVLoader: missing target column '" + target_power + "'");
        if (s_idx < 0)
            throw std::runtime_error(
                "CSVLoader: missing target column '" + target_status + "'");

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
            s.truth_power  = parse_double(cells[p_idx]);
            s.truth_status = parse_double(cells[s_idx]);
            rows.push_back(std::move(s));
        }

        std::cout << "[CSVLoader] loaded " << rows.size() << " rows from "
                  << path << "\n";
        return rows;
    }

private:
    static int find_col(const std::vector<std::string>& header,
                        const std::string& name)
    {
        for (size_t c = 0; c < header.size(); ++c)
            if (header[c] == name) return static_cast<int>(c);
        return -1;
    }

    static std::vector<std::string> split(const std::string& s, char sep)
    {
        std::vector<std::string> out;
        std::string token;
        std::istringstream is(s);
        while (std::getline(is, token, sep))
        {
            // trim trailing \r (Windows line endings) and stray spaces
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