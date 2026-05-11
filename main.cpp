// test_power_engine_fixed.cpp
// Fixed version - properly reads state strings from CSV

#include "onnx_power_engine.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <map>
#include <cmath>

using namespace std;

struct Sample {
    string state;
    double power;
};

vector<Sample> load_csv(const string& path) {
    vector<Sample> samples;
    ifstream file(path);
    if (!file.is_open()) {
        cerr << "ERROR: Cannot open " << path << endl;
        return samples;
    }

    string line;
    // Skip header
    getline(file, line);
    cout << "Header: " << line << endl;

    int line_num = 0;
    while (getline(file, line)) {
        line_num++;
        if (line.empty()) continue;

        stringstream ss(line);
        string token;
        
        // Parse CSV columns
        vector<string> columns;
        while (getline(ss, token, ',')) {
            columns.push_back(token);
        }
        
        if (columns.size() < 5) {
            cout << "Line " << line_num << ": only " << columns.size() 
                 << " columns, skipping" << endl;
            continue;
        }
        
        // Columns: 0=Timings, 1=Voltage, 2=Current, 3=Power, 4=Status, ...
        string power_str = columns[3];
        string state_str = columns[4];
        
        // Clean power string
        power_str.erase(remove(power_str.begin(), power_str.end(), '"'), power_str.end());
        replace(power_str.begin(), power_str.end(), ',', '.');
        
        double power = 0.0;
        try {
            power = stod(power_str);
        } catch (...) {
            continue;
        }
        
        // Clean state string
        state_str.erase(remove(state_str.begin(), state_str.end(), '"'), state_str.end());
        // Remove trailing commas
        while (!state_str.empty() && state_str.back() == ',')
            state_str.pop_back();
        // Trim whitespace
        size_t start = state_str.find_first_not_of(" \t");
        size_t end = state_str.find_last_not_of(" \t");
        if (start != string::npos && end != string::npos) {
            state_str = state_str.substr(start, end - start + 1);
        }
        
        // Remove " Bluetooth" suffix
        size_t bt_pos = state_str.find(" Bluetooth");
        if (bt_pos != string::npos)
            state_str = state_str.substr(0, bt_pos);
        
        // Filter valid samples
        if (power > 0.01 && !state_str.empty()) {
            samples.push_back({state_str, power});
            
            // Debug first few samples
            if (samples.size() <= 5) {
                cout << "Sample " << samples.size() << ": state='" 
                     << state_str << "', power=" << power << endl;
            }
        }
    }

    cout << "\nLoaded " << samples.size() << " samples from CSV" << endl;
    return samples;
}

int main(int argc, char* argv[]) {
    cout << "\n";
    cout << "============================================================\n";
    cout << "LSTM Power Predictor - Standalone C++ Test (FIXED)\n";
    cout << "============================================================\n\n";

    // Load state names from training artifacts (must match order from training)
    vector<string> state_names;
    ifstream state_file("lstm_artifacts/state_names.txt");
    if (state_file.is_open()) {
        string line;
        while (getline(state_file, line)) {
            if (!line.empty())
                state_names.push_back(line);
        }
        state_file.close();
        cout << "Loaded " << state_names.size() << " states from file:\n";
        for (size_t i = 0; i < state_names.size(); ++i) {
            cout << "  " << i << ": '" << state_names[i] << "'\n";
        }
    } else {
        // Fallback states in the correct order (matches training)
        state_names = {
            "At Work (In the Office)",
            "At Work (Not in the office)",
            "Not at Work"
        };
        cout << "Using fallback states:\n";
        for (size_t i = 0; i < state_names.size(); ++i) {
            cout << "  " << i << ": '" << state_names[i] << "'\n";
        }
    }

    // Configure ONNX engine
    ONNXPowerConfig cfg;
    cfg.model_path = "lstm_artifacts/power_lstm.onnx";
    cfg.seq_len = 16;
    
    // Load scaler parameters
    ifstream mean_file("lstm_artifacts/power_mean.txt");
    ifstream std_file("lstm_artifacts/power_std.txt");
    if (mean_file.is_open() && std_file.is_open()) {
        mean_file >> cfg.power_mean;
        std_file >> cfg.power_std;
        cout << "\nLoaded scaler: mean=" << cfg.power_mean 
             << " W, std=" << cfg.power_std << " W\n";
    } else {
        cfg.power_mean = 1.034920;
        cfg.power_std = 0.069938;
        cout << "\nUsing default scaler: mean=" << cfg.power_mean 
             << " W, std=" << cfg.power_std << " W\n";
    }
    cfg.ema_alpha = 0.05;

    cout << "\nConfiguration:\n";
    cout << "  Model:    " << cfg.model_path << "\n";
    cout << "  Seq len:  " << cfg.seq_len << "\n";
    cout << "  States:   " << state_names.size() << "\n\n";

    // Create the ONNX engine
    ONNXPowerEngine engine(state_names, cfg);

    // Load test data
    string csv_path = "/home/andrei28/FDL2026/datasets/DVCOn_challenge_dataset.csv";
    vector<Sample> samples = load_csv(csv_path);
    
    if (samples.empty()) {
        cerr << "No samples loaded. Exiting." << endl;
        return 1;
    }

    // Run prediction
    cout << "\nRunning predictions on " << samples.size() << " samples...\n";
    cout << "(First " << cfg.seq_len << " samples are warm-up period)\n\n";

    vector<double> predictions;
    vector<double> actuals;
    vector<string> states;
    vector<double> errors;

    auto start_time = chrono::high_resolution_clock::now();

    int warmup_samples = 0;
    
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto& s = samples[i];
        
        // Predict before seeing actual
        double predicted = engine.predict(s.state);
        
        // Count warmup samples
        if (engine.real_samples() < cfg.seq_len) {
            warmup_samples++;
        } else {
            // Store results for metrics (skip warm-up period)
            predictions.push_back(predicted);
            actuals.push_back(s.power);
            states.push_back(s.state);
            errors.push_back(abs(predicted - s.power));
        }
        
        // Update engine with ground truth
        engine.push_sample(s.state, s.power);
        
        // Progress indicator
        if ((i + 1) % 500 == 0) {
            cout << "  Processed " << (i + 1) << "/" << samples.size() 
                 << " samples (warmup: " << warmup_samples << ")\r" << flush;
        }
    }

    auto end_time = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::milliseconds>(end_time - start_time);

    cout << "\n\n";
    cout << "============================================================\n";
    cout << "RESULTS\n";
    cout << "============================================================\n";
    
    cout << "\nSimulation Statistics:\n";
    cout << "  Total samples processed: " << samples.size() << "\n";
    cout << "  Warmup samples:          " << warmup_samples << "\n";
    cout << "  Samples with prediction: " << predictions.size() << "\n";
    cout << "  Real samples in engine:  " << engine.real_samples() << "\n";
    cout << "  Last prediction:         " << engine.last_prediction() << " W\n";
    cout << "  Execution time:          " << duration.count() << " ms\n";

    if (predictions.empty()) {
        cout << "\nWARNING: No predictions available. Make sure you have at least "
             << cfg.seq_len << " samples.\n";
        return 0;
    }

    // Calculate metrics
    double sum_abs_err = 0;
    double sum_sq_err = 0;
    double max_err = 0;
    double sum_actual = 0;
    double sum_ape = 0;
    int ape_count = 0;

    for (size_t i = 0; i < predictions.size(); ++i) {
        double err = errors[i];
        sum_abs_err += err;
        sum_sq_err += err * err;
        max_err = max(max_err, err);
        sum_actual += actuals[i];
        
        if (actuals[i] > 0.01) {
            sum_ape += abs((actuals[i] - predictions[i]) / actuals[i]);
            ape_count++;
        }
    }

    double mae = sum_abs_err / predictions.size();
    double rmse = sqrt(sum_sq_err / predictions.size());
    double mape = (sum_ape / ape_count) * 100;
    double mean_actual = sum_actual / predictions.size();

    // Calculate R²
    double sum_sq_total = 0;
    for (double actual : actuals) {
        double diff = actual - mean_actual;
        sum_sq_total += diff * diff;
    }
    double r2 = 1.0 - (sum_sq_err / sum_sq_total);

    cout << "\nOverall Metrics:\n";
    cout << "  MAE:  " << fixed << setprecision(6) << mae << " W\n";
    cout << "  RMSE: " << rmse << " W\n";
    cout << "  MAPE: " << mape << " %\n";
    cout << "  R²:   " << r2 << "\n";
    cout << "  Max error: " << max_err << " W\n";
    cout << "  Mean actual: " << mean_actual << " W\n";

    // Per-state metrics
    map<string, vector<double>> state_errors;
    map<string, vector<double>> state_actuals;
    map<string, vector<double>> state_predictions;

    for (size_t i = 0; i < predictions.size(); ++i) {
        state_errors[states[i]].push_back(errors[i]);
        state_actuals[states[i]].push_back(actuals[i]);
        state_predictions[states[i]].push_back(predictions[i]);
    }

    cout << "\nPer-State Metrics:\n";
    cout << string(60, '-') << "\n";
    
    for (const auto& [state, errs] : state_errors) {
        double state_mae = 0;
        for (double e : errs) state_mae += e;
        state_mae /= errs.size();
        
        double state_mean_actual = 0;
        for (double a : state_actuals[state]) state_mean_actual += a;
        state_mean_actual /= state_actuals[state].size();
        
        double state_mape = 0;
        int cnt = 0;
        for (size_t i = 0; i < state_actuals[state].size(); ++i) {
            if (state_actuals[state][i] > 0.01) {
                state_mape += abs((state_actuals[state][i] - state_predictions[state][i]) 
                                   / state_actuals[state][i]);
                cnt++;
            }
        }
        if (cnt > 0) state_mape = (state_mape / cnt) * 100;
        
        cout << "\n  '" << state << "':\n";
        cout << "    Samples: " << errs.size() << "\n";
        cout << "    MAE:     " << fixed << setprecision(6) << state_mae << " W\n";
        cout << "    MAPE:    " << state_mape << " %\n";
        cout << "    Mean actual: " << state_mean_actual << " W\n";
    }

    // Save detailed results to CSV
    ofstream out("prediction_results.csv");
    out << "state,actual_power,predicted_power,absolute_error\n";
    for (size_t i = 0; i < predictions.size(); ++i) {
        out << states[i] << ","
            << actuals[i] << ","
            << predictions[i] << ","
            << errors[i] << "\n";
    }
    out.close();
    cout << "\nDetailed results saved to: prediction_results.csv\n";

    // Print first few predictions as sample
    cout << "\nSample predictions (first 10 after warm-up):\n";
    cout << string(80, '-') << "\n";
    cout << left << setw(35) << "State" 
         << setw(15) << "Actual (W)" 
         << setw(15) << "Predicted (W)"
         << setw(15) << "Error (W)" << "\n";
    cout << string(80, '-') << "\n";
    
    for (size_t i = 0; i < min(size_t(10), predictions.size()); ++i) {
        string display_state = states[i];
        if (display_state.length() > 33) display_state = display_state.substr(0, 30) + "...";
        cout << left << setw(35) << display_state
             << setw(15) << fixed << setprecision(4) << actuals[i]
             << setw(15) << predictions[i]
             << setw(15) << errors[i] << "\n";
    }

    cout << "\n============================================================\n";
    cout << "Test completed successfully!\n";
    cout << "============================================================\n";

    return 0;
}