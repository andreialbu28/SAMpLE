#ifndef CSV_LOADER_H
#define CSV_LOADER_H

/******************************************************************************
 * @file    csv_loader.h
 * @brief   Tiny header-only CSV reader shared by all model pipelines.
 *
 * The test_set.csv produced by each training pipeline has the layout:
 *
 *   <feature_col_0>, ..., <feature_col_N-1>, <target_col>
 *
 * The header row is mandatory; columns are looked up by name so the
 * reader is resilient to column-order changes across pipelines.
 *
 * No third-party CSV library is used: the format is well-formed
 * (comma separator, no quoted fields, no embedded commas), so a
 * straightforward std::getline parser is the simplest correct solution.
 *
 * Shared by
 * ---------
 *   models/rf/   — rf_artifacts/test_set.csv   (11 features, no zone2/3)
 *   models/lstm/ — lstm_artifacts/test_set.csv  (11 features, with zone2/3)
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
    std::vector<double> features;      // ordered to match requested feature columns
    double              ground_truth;  // target column value
};

class CSVLoader
{
public:
    /**
     * @brief Load a test CSV file. Throws std::runtime_error on any failure.
     *
     * @param path           Path to the CSV file.
     * @param feature_names  Ordered list of feature column names.
     *                       Each returned sample.features follows this order.
     * @param target_name    Name of the ground-truth column (e.g. "zone1_power").
     * @return               Vector of TestSample, one per data row.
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

        // Map each requested feature name to its column index
        std::vector<int> feat_idx(feature_names.size(), -1);
        for (std::size_t f = 0; f < feature_names.size(); ++f)
        {
            for (std::size_t c = 0; c < header.size(); ++c)
            {
                if (header[c] == feature_names[f])
                { feat_idx[f] = static_cast<int>(c); break; }
            }
            if (feat_idx[f] < 0)
                throw std::runtime_error(
                    "CSVLoader: missing column '" + feature_names[f] +
                    "' in " + path);
        }

        // Map target column
        int target_idx = -1;
        for (std::size_t c = 0; c < header.size(); ++c)
            if (header[c] == target_name)
            { target_idx = static_cast<int>(c); break; }
        if (target_idx < 0)
            throw std::runtime_error(
                "CSVLoader: missing target column '" + target_name +
                "' in " + path);

        // -- rows --
        std::vector<TestSample> rows;
        std::string line;
        std::size_t line_no = 1;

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
                s.features.push_back(parse_double(cells[static_cast<std::size_t>(idx)]));
            s.ground_truth = parse_double(cells[static_cast<std::size_t>(target_idx)]);
            rows.push_back(std::move(s));
        }

        std::cout << "[CSVLoader] loaded " << rows.size()
                  << " rows from " << path << "\n";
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
            // trim trailing \r (Windows line endings) and spaces
            while (!token.empty() &&
                   (token.back() == '\r' || token.back() == ' '))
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