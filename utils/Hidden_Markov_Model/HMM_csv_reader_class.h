#ifndef __CSV_READER_CLASS_H__
#define __CSV_READER_CLASS_H__

/**************************************************************
 * @file HMM_csv_reader_class.h
 * @brief Generic CSV parser.
 *
 *  Capabilities
 *  ------------
 *  - Auto-detects delimiter (; , \t |) by scoring the header line.
 *  - Auto-detects column roles by matching header keywords
 *    (case-insensitive) for: timing, voltage, current, power, status.
 *  - If a direct "power" column is absent but both voltage and current
 *    columns exist, power is computed as V x I.
 *  - Handles European decimal comma ("1,5" -> 1.5) in numeric fields.
 *  - Parses timestamps in HH:MM:SS format or plain seconds to infer Ts.
 *  - Fills the global `dataset_info` descriptor so every other module
 *    can discover the dataset structure without any hardcoding.
 *  - Computes per-state power statistics after parsing.
 **************************************************************/

#include "HMM_utils.h"
#include <cctype>
#include <cmath>
#include <stdexcept>

class CSV_reader
{
    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------
    static string to_lower(const string &s)
    {
        string r = s;
        for (auto &c : r) c = (char)tolower((unsigned char)c);
        return r;
    }

    static string trim(const string &s)
    {
        size_t b = s.find_first_not_of(" \t\r\n\"");
        size_t e = s.find_last_not_of(" \t\r\n\"");
        return (b == string::npos) ? "" : s.substr(b, e - b + 1);
    }

    // Replace European decimal comma inside a numeric token.
    // Only replaces a comma that is surrounded by digits on both sides,
    // so it does not corrupt thousands separators like "1,000,000".
    static double parse_double(const string &tok)
    {
        string s = tok;
        for (size_t i = 1; i + 1 < s.size(); i++)
            if (s[i] == ',' && isdigit((unsigned char)s[i-1])
                             && isdigit((unsigned char)s[i+1]))
                s[i] = '.';
        return stod(s);
    }

    // Parse a timestamp to seconds.
    // Supports HH:MM:SS (and HH:MM:SS.mmm) as well as plain numeric seconds.
    static double parse_timestamp_seconds(const string &s)
    {
        // HH:MM:SS or HH:MM:SS.fraction
        if (s.size() >= 7 && s[2] == ':' && s[5] == ':')
        {
            int h   = stoi(s.substr(0, 2));
            int m   = stoi(s.substr(3, 2));
            double sec = stod(s.substr(6));   // handles fractional seconds too
            return h * 3600.0 + m * 60.0 + sec;
        }
        // Fallback: plain number
        return stod(s);
    }

    // -----------------------------------------------------------------------
    // Auto-detect delimiter by counting occurrences on the header line
    // -----------------------------------------------------------------------
    static char detect_delimiter(const string &header_line)
    {
        const char candidates[] = {';', ',', '\t', '|'};
        int best_count = -1;
        char best = ';';
        for (char c : candidates)
        {
            int cnt = (int)count(header_line.begin(), header_line.end(), c);
            if (cnt > best_count) { best_count = cnt; best = c; }
        }
        return best;
    }

    // -----------------------------------------------------------------------
    // Split a line by delimiter, trim each token
    // -----------------------------------------------------------------------
    static vector<string> split(const string &line, char delim)
    {
        vector<string> out;
        stringstream ss(line);
        string tok;
        while (getline(ss, tok, delim))
            out.push_back(trim(tok));
        return out;
    }

    // -----------------------------------------------------------------------
    // Map a header token to a known column role (keyword matching)
    // -----------------------------------------------------------------------
    static void assign_column(const string &header_tok, int col_idx,
                               Dataset_information &di)
    {
        string h = to_lower(header_tok);

        // Timing / timestamp
        if (h.find("time") != string::npos ||
            h.find("stamp") != string::npos ||
            h.find("date")  != string::npos ||
            h == "t")
        {
            if (di.column_timestamp < 0) di.column_timestamp = col_idx;
            return;
        }
        // Voltage
        if (h.find("volt") != string::npos || h == "v" || h == "u")
        {
            if (di.column_voltage < 0) di.column_voltage = col_idx;
            return;
        }
        // Current
        if (h.find("curr") != string::npos ||
            h.find("ampere") != string::npos ||
            h == "i" || h == "a")
        {
            if (di.column_current < 0) di.column_current = col_idx;
            return;
        }
        // Power (check before status to avoid "power_state" matching here)
        if ((h.find("power") != string::npos ||
             h.find("watt")  != string::npos ||
             h == "p" || h == "w")
            && h.find("state")  == string::npos
            && h.find("status") == string::npos)
        {
            if (di.column_power < 0) di.column_power = col_idx;
            return;
        }
        // Status / state (categorical label)
        if (h.find("status")  != string::npos ||
            h.find("state")   != string::npos ||
            h.find("mode")    != string::npos ||
            h.find("label")   != string::npos ||
            h.find("class")   != string::npos ||
            h.find("categor") != string::npos)
        {
            if (di.column_status < 0) di.column_status = col_idx;
            return;
        }
    }

public:
    // -----------------------------------------------------------------------
    // Main entry point
    // -----------------------------------------------------------------------
    bool parse_CSV_file(const string &csv_file)
    {
        ifstream file(csv_file);
        if (!file.is_open())
        {
            cerr << "[CSV_reader] Cannot open: " << csv_file << endl;
            return false;
        }

        // Step 1: read header line
        string header_line;
        if (!getline(file, header_line))
        {
            cerr << "[CSV_reader] Empty file: " << csv_file << endl;
            return false;
        }

        Dataset_information &di = dataset_info;
        di.delimiter = detect_delimiter(header_line);

        vector<string> headers = split(header_line, di.delimiter);
        cout << "[CSV_reader] Detected delimiter: '"
             << di.delimiter << "'" << endl;
        cout << "[CSV_reader] Header columns (" << headers.size() << "):" << endl;
        for (size_t i = 0; i < headers.size(); i++)
            cout << "  [" << i << "] " << headers[i] << endl;

        // Step 2: map header tokens to column roles
        for (size_t i = 0; i < headers.size(); i++)
            assign_column(headers[i], (int)i, di);

        // Step 3: validate – need at least status + power (or V+I)
        if (di.column_status < 0)
        {
            cerr << "[CSV_reader] ERROR: could not identify a status/state column.\n"
                 << "  Rename the column to contain 'status', 'state', 'mode', "
                 << "'label', 'class', or 'category'." << endl;
            return false;
        }
        bool has_direct_power = (di.column_power >= 0);
        bool has_vi           = (di.column_voltage >= 0 && di.column_current >= 0);
        if (!has_direct_power && !has_vi)
        {
            cerr << "[CSV_reader] ERROR: no power column and no V+I columns found.\n"
                 << "  Need a 'power'/'watt' column, or both 'voltage' and 'current'."
                 << endl;
            return false;
        }

        cout << "[CSV_reader] Column mapping:" << endl;
        if (di.column_timestamp >= 0) cout << "  timestamp -> col " << di.column_timestamp << endl;
        if (di.column_voltage   >= 0) cout << "  voltage   -> col " << di.column_voltage   << endl;
        if (di.column_current   >= 0) cout << "  current   -> col " << di.column_current   << endl;
        if (di.column_power     >= 0) cout << "  power     -> col " << di.column_power << " (direct)" << endl;
        else                          cout << "  power     -> computed as V*I" << endl;
        cout << "  status    -> col " << di.column_status << endl;

        // Step 4: parse data rows
        string line;
        int    skipped  = 0;
        int    max_needed = max({di.column_status,
                                 has_direct_power ? di.column_power    : 0,
                                 di.column_voltage >= 0 ? di.column_voltage : 0,
                                 di.column_current >= 0 ? di.column_current : 0,
                                 di.column_timestamp >= 0 ? di.column_timestamp : 0});

        while (getline(file, line))
        {
            if (line.empty()) continue;
            vector<string> tok = split(line, di.delimiter);

            if ((int)tok.size() <= max_needed) { skipped++; continue; }

            Measurement_Data d;

            // timestamp (optional)
            if (di.column_timestamp >= 0)
                d.timestamp = tok[di.column_timestamp];

            // voltage (optional)
            if (di.column_voltage >= 0)
            {
                try { d.voltage = parse_double(tok[di.column_voltage]); }
                catch (...) { skipped++; continue; }
            }

            // current (optional)
            if (di.column_current >= 0)
            {
                try { d.current = parse_double(tok[di.column_current]); }
                catch (...) { skipped++; continue; }
            }

            // power: direct or derived
            if (has_direct_power)
            {
                try { d.power = parse_double(tok[di.column_power]); }
                catch (...) { skipped++; continue; }
            }
            else
            {
                d.power = d.voltage * d.current;
            }

            // status (required)
            d.status = tok[di.column_status];
            if (d.status.empty()) { skipped++; continue; }

            // store
            if (di.column_timestamp >= 0) timestamps.push_back(d.timestamp);
            if (di.column_voltage   >= 0) voltages.push_back(d.voltage);
            if (di.column_current   >= 0) currents.push_back(d.current);
            powers.push_back(d.power);
            states.push_back(d.status);
            measurements.push_back(d);
        }
        file.close();

        if (measurements.empty())
        {
            cerr << "[CSV_reader] ERROR: no valid rows parsed." << endl;
            return false;
        }

        cout << "[CSV_reader] Parsed " << measurements.size()
             << " rows  (" << skipped << " skipped)." << endl;

        // Step 5: compute statistics (fills dataset_info)
        compute_statistics();

        di.powers_ref_empty = false;
        return true;
    }

    // -----------------------------------------------------------------------
    // Const-reference getters
    // -----------------------------------------------------------------------
    const vector<string>&      get_timings()  const { return timestamps;   }
    const vector<double>&      get_voltages() const { return voltages;     }
    const vector<double>&      get_currents() const { return currents;     }
    const vector<double>&      get_powers()   const { return powers;       }
    const vector<string>&      get_states()   const { return states;       }
    const Dataset_information& get_info()     const { return dataset_info; }

private:
    // -----------------------------------------------------------------------
    void compute_statistics()
    {
        Dataset_information &di = dataset_info;

        // Unique states
        set<string> uq(states.begin(), states.end());
        di.unique_states.assign(uq.begin(), uq.end());
        di.num_states = (int)di.unique_states.size();
        for (int i = 0; i < di.num_states; i++)
            di.state_to_index[di.unique_states[i]] = i;

        cout << "[CSV_reader] Discovered " << di.num_states << " states:" << endl;
        for (const auto &s : di.unique_states)
            cout << "  '" << s << "'" << endl;

        // Global power range
        di.power_min  = *min_element(powers.begin(), powers.end());
        di.power_max  = *max_element(powers.begin(), powers.end());
        di.power_mean = accumulate(powers.begin(), powers.end(), 0.0)
                        / (double)powers.size();

        cout << "[CSV_reader] Power range: ["
             << di.power_min << ", " << di.power_max << "] W"
             << "  mean=" << di.power_mean << " W" << endl;

        // Per-state statistics
        map<string,double> sum_p, s_min, s_max;
        map<string,int>    cnt;
        for (const auto &s : di.unique_states)
        {
            sum_p[s] = 0.0;
            s_min[s] =  numeric_limits<double>::max();
            s_max[s] = -numeric_limits<double>::max();
            cnt  [s] = 0;
        }
        for (size_t i = 0; i < states.size(); i++)
        {
            const string &s = states[i];
            double p = powers[i];
            sum_p[s] += p;
            if (p < s_min[s]) s_min[s] = p;
            if (p > s_max[s]) s_max[s] = p;
            cnt[s]++;
        }
        cout << "[CSV_reader] Per-state power statistics:" << endl;
        for (const auto &s : di.unique_states)
        {
            double avg = (cnt[s] > 0) ? sum_p[s] / cnt[s] : di.power_mean;
            di.state_avg_power[s] = avg;
            di.state_min_power[s] = s_min[s];
            di.state_max_power[s] = s_max[s];
            cout << "  " << s
                 << "  avg=" << fixed << setprecision(3) << avg << " W"
                 << "  min=" << s_min[s] << "  max=" << s_max[s]
                 << "  n="  << cnt[s] << endl;
        }

        // Infer timestep from timestamp column
        // Supports HH:MM:SS and plain numeric seconds
        if (timestamps.size() >= 2)
        {
            try
            {
                double t0 = parse_timestamp_seconds(timestamps[0]);
                double t1 = parse_timestamp_seconds(timestamps[1]);
                double dt = abs(t1 - t0);
                if (dt > 0.0) di.timestep_seconds = dt;
            }
            catch (...) { /* handled below */ }
        }

        if (di.timestep_seconds <= 0.0)
        {
            di.timestep_seconds = 1.0;
            cout << "[CSV_reader] Could not infer timestep, defaulting to 1.0 s" << endl;
        }

        cout << "[CSV_reader] Inferred timestep: "
             << di.timestep_seconds << " s" << endl;
    }
};

#endif // __CSV_READER_CLASS_H__