#include <systemc.h>
#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <memory>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <iomanip>

// Constants
constexpr int SEQ_LEN = 24;      // 24 timesteps (4 hours at 10-min intervals)
constexpr int N_FEATURES = 11;   // 11 input features
constexpr int BUFFER_SIZE = SEQ_LEN * N_FEATURES;

class ONNXPredictor {
public:
    ONNXPredictor(const char* model_path) 
        : env(ORT_LOGGING_LEVEL_WARNING, "ONNXPredictor") {
        
        try {
            Ort::SessionOptions session_options;
            session_options.SetIntraOpNumThreads(1);
            session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
            
            session = std::make_unique<Ort::Session>(env, model_path, session_options);
            
            Ort::AllocatorWithDefaultOptions allocator;
            size_t num_inputs = session->GetInputCount();
            size_t num_outputs = session->GetOutputCount();
            
            std::cout << "✅ Model loaded: " << model_path << std::endl;
            std::cout << "   Inputs: " << num_inputs << ", Outputs: " << num_outputs << std::endl;
            
        } catch (const Ort::Exception& e) {
            std::cerr << "❌ Failed to load model: " << e.what() << std::endl;
            throw;
        }
    }
    
    float predict(const std::vector<float>& input) {
        if (input.size() != BUFFER_SIZE) {
            std::cerr << "Invalid input size: " << input.size() 
                      << " expected: " << BUFFER_SIZE << std::endl;
            return 0.0f;
        }
        
        try {
            std::vector<int64_t> input_shape = {1, SEQ_LEN, N_FEATURES};
            Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                memory_info, 
                const_cast<float*>(input.data()), 
                input.size(),
                input_shape.data(), 
                input_shape.size()
            );
            
            const char* input_names[] = {"input"};
            const char* output_names[] = {"output"};
            
            auto output_tensors = session->Run(
                Ort::RunOptions{nullptr},
                input_names, &input_tensor, 1,
                output_names, 1
            );
            
            float* output_data = output_tensors[0].GetTensorMutableData<float>();
            return output_data[0];
            
        } catch (const Ort::Exception& e) {
            std::cerr << "❌ Inference failed: " << e.what() << std::endl;
            return 0.0f;
        }
    }
    
    bool isValid() const {
        return session != nullptr;
    }
    
private:
    Ort::Env env;
    std::unique_ptr<Ort::Session> session;
};

// Forward declaration — SlidingWindowBuffer needs NormParams
struct NormParams;

// ─────────────────────────────────────────────────────────────────────────────
// Sliding window buffer manager
//
// FIX: every raw feature is z-score normalised before being pushed into the
//      buffer, so the LSTM always receives data in the same distribution it
//      was trained on.
// ─────────────────────────────────────────────────────────────────────────────
class SlidingWindowBuffer {
public:
    SlidingWindowBuffer() : buffer(BUFFER_SIZE, 0.0f) {
        // Buffer is zero-initialised; warm-up happens in run() before the
        // first inference, so the initial content does not matter.
    }

    // ── internal shift ───────────────────────────────────────────────────────
    void shift(const std::vector<float>& new_values) {
        if ((int)new_values.size() != N_FEATURES) {
            std::cerr << "ERROR: Expected " << N_FEATURES
                      << " features, got " << new_values.size() << std::endl;
            return;
        }
        // Slide the window one timestep to the left
        std::copy(buffer.begin() + N_FEATURES, buffer.end(), buffer.begin());
        // Append new (already normalised) values at the end
        std::copy(new_values.begin(), new_values.end(),
                  buffer.end() - N_FEATURES);
    }

    // ── public update: accepts RAW physical values + norm params ─────────────
    //
    // Feature order must match train_real.py feature_columns:
    //   [temp_outdoor, humidity, wind_speed, solar_rad, rainfall,
    //    zone2_power,  zone3_power,
    //    hour_sin, hour_cos, dow_sin, dow_cos]
    //
    void update(float temp, float humidity, float wind, float solar, float rain,
                float zone2_power, float zone3_power,
                int hour, int day_of_week,
                const NormParams& norm);   // defined after NormParams

    const std::vector<float>& data() const { return buffer; }
    size_t size() const { return buffer.size(); }

private:
    std::vector<float> buffer;
};

// Normalization parameters container
struct NormParams {
    std::vector<float> mean;
    std::vector<float> std;
    float target_mean;
    float target_std;

    // ── Feature index mapping (must match train_real.py feature_columns) ──
    //   0  temp_outdoor
    //   1  humidity
    //   2  wind_speed
    //   3  solar_rad
    //   4  rainfall
    //   5  zone2_power
    //   6  zone3_power
    //   7  hour_sin
    //   8  hour_cos
    //   9  dow_sin
    //  10  dow_cos
    //
    // Default values are dataset means / stds from the Tetuan City dataset.
    // They are overwritten when norm_mean.txt / norm_std.txt are present.
    NormParams()
        : mean({18.82f, 68.26f, 1.96f, 189.7f, 0.051f,
                15527.f, 12516.f, 0.0f, 0.0f, 0.0f, 0.0f}),
          std ({5.81f,  15.55f, 2.35f, 267.0f, 0.196f,
                3830.f,  3104.f, 0.707f, 0.707f, 0.707f, 0.707f}),
          target_mean(21041.7f),
          target_std (5200.81f) {}

    bool loadFromFiles(const std::string& mean_file, const std::string& std_file) {
        std::ifstream mean_fs(mean_file);
        std::ifstream std_fs(std_file);

        if (!mean_fs.good() || !std_fs.good()) {
            std::cerr << "⚠️  Could not load norm files, using default values" << std::endl;
            return false;
        }

        for (int i = 0; i < N_FEATURES; i++) {
            if (!(mean_fs >> mean[i]) || !(std_fs >> std[i])) {
                std::cerr << "⚠️  Failed to read norm parameters at index " << i << std::endl;
                return false;
            }
        }

        std::cout << "✅ Loaded normalization parameters (first 3 features):" << std::endl;
        std::cout << "   Feature0 mean: " << mean[0] << ", std: " << std[0] << std::endl;
        std::cout << "   Feature1 mean: " << mean[1] << ", std: " << std[1] << std::endl;
        std::cout << "   Feature2 mean: " << mean[2] << ", std: " << std[2] << std::endl;

        // Load target normalization (written by the fixed train_real.py)
        std::ifstream target_file("target_norm.txt");
        if (target_file.good()) {
            target_file >> target_mean >> target_std;
            std::cout << "✅ Loaded target normalization: mean=" << target_mean
                      << ", std=" << target_std << std::endl;
            target_file.close();
        } else {
            std::cout << "⚠️  target_norm.txt not found — using default target normalization"
                      << std::endl;
            std::cout << "   Run train_real.py again to generate it." << std::endl;
        }

        return true;
    }

    // ── z-score normalise a single raw feature value ──────────────────────
    float normalizeFeature(int idx, float raw_value) const {
        float denom = std[idx] + 1e-8f;   // guard against zero std
        return (raw_value - mean[idx]) / denom;
    }

    // ── denormalise a model output back to Watts ──────────────────────────
    float denormalize(float normalized_value) const {
        return normalized_value * target_std + target_mean;
    }
};

// SlidingWindowBuffer::update()  —  defined here because it needs NormParams
//
// Every raw physical value is z-score normalised before being written into
// the ring buffer.  This is the fix for the "flat prediction" bug: the LSTM
// was receiving un-normalised features (e.g. zone2_power ~22 000 W instead
// of ~0.0 in normalised space), causing the network to saturate and output a
// nearly constant value.
// ─────────────────────────────────────────────────────────────────────────────
void SlidingWindowBuffer::update(
        float temp, float humidity, float wind, float solar, float rain,
        float zone2_power, float zone3_power,
        int   hour, int day_of_week,
        const NormParams& norm)
{
    // Cyclical time encodings (already in [-1, 1] — no further scaling needed)
    float hour_sin = std::sin(2.0f * M_PI * hour        / 24.0f);
    float hour_cos = std::cos(2.0f * M_PI * hour        / 24.0f);
    float dow_sin  = std::sin(2.0f * M_PI * day_of_week /  7.0f);
    float dow_cos  = std::cos(2.0f * M_PI * day_of_week /  7.0f);

    // Normalise each feature with its own mean/std from the scaler
    std::vector<float> normalised = {
        norm.normalizeFeature(0, temp),        // temp_outdoor
        norm.normalizeFeature(1, humidity),    // humidity
        norm.normalizeFeature(2, wind),        // wind_speed
        norm.normalizeFeature(3, solar),       // solar_rad
        norm.normalizeFeature(4, rain),        // rainfall
        norm.normalizeFeature(5, zone2_power), // zone2_power  ← was raw before
        norm.normalizeFeature(6, zone3_power), // zone3_power  ← was raw before
        hour_sin,                              // already in normalised range
        hour_cos,
        dow_sin,
        dow_cos
    };

    shift(normalised);
}

// Metrics calculator for validation
struct Metrics {
    double mae;
    double rmse;
    double mape;
    double r2;
    double correlation;
    double min_val;
    double max_val;
    double mean_val;
    double std_val;
    
    void calculate(const std::vector<double>& actual, const std::vector<double>& predicted) {
        int n = actual.size();
        if (n == 0) return;
        
        std::vector<double> errors(n);
        std::vector<double> abs_errors(n);
        std::vector<double> pct_errors(n);
        
        // Calculate stats
        double sum_actual = 0.0, sum_pred = 0.0;
        min_val = actual[0];
        max_val = actual[0];
        
        for (int i = 0; i < n; i++) {
            errors[i] = actual[i] - predicted[i];
            abs_errors[i] = std::abs(errors[i]);
            pct_errors[i] = (abs_errors[i] / actual[i]) * 100.0;
            sum_actual += actual[i];
            sum_pred += predicted[i];
            min_val = std::min(min_val, actual[i]);
            max_val = std::max(max_val, actual[i]);
        }
        
        mean_val = sum_actual / n;
        
        // Standard deviation
        double sq_sum = 0.0;
        for (int i = 0; i < n; i++) {
            sq_sum += (actual[i] - mean_val) * (actual[i] - mean_val);
        }
        std_val = std::sqrt(sq_sum / n);
        
        // MAE
        mae = std::accumulate(abs_errors.begin(), abs_errors.end(), 0.0) / n;
        
        // RMSE
        double mse = std::accumulate(errors.begin(), errors.end(), 0.0, 
            [](double acc, double e) { return acc + e * e; }) / n;
        rmse = std::sqrt(mse);
        
        // MAPE
        mape = std::accumulate(pct_errors.begin(), pct_errors.end(), 0.0) / n;
        
        // R-squared
        double ss_res = std::accumulate(errors.begin(), errors.end(), 0.0,
            [](double acc, double e) { return acc + e * e; });
        double ss_tot = std::accumulate(actual.begin(), actual.end(), 0.0,
            [this](double acc, double a) { return acc + (a - this->mean_val) * (a - this->mean_val); });
        r2 = 1 - (ss_res / ss_tot);
        
        // Correlation
        double mean_pred = sum_pred / n;
        double cov = 0.0, var_actual = 0.0, var_pred = 0.0;
        for (int i = 0; i < n; i++) {
            cov += (actual[i] - mean_val) * (predicted[i] - mean_pred);
            var_actual += (actual[i] - mean_val) * (actual[i] - mean_val);
            var_pred += (predicted[i] - mean_pred) * (predicted[i] - mean_pred);
        }
        correlation = cov / std::sqrt(var_actual * var_pred);
    }
    
    void print() const {
        std::cout << "\n========================================" << std::endl;
        std::cout << "VALIDATION METRICS" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Error Metrics:" << std::endl;
        std::cout << "  MAE:  " << mae << " W" << std::endl;
        std::cout << "  RMSE: " << rmse << " W" << std::endl;
        std::cout << "  MAPE: " << mape << "%" << std::endl;
        std::cout << "  R²:   " << r2 << std::endl;
        std::cout << "  Corr: " << correlation << std::endl;
        std::cout << "\nData Statistics:" << std::endl;
        std::cout << "  Mean: " << mean_val << " W" << std::endl;
        std::cout << "  Std:  " << std_val << " W" << std::endl;
        std::cout << "  Min:  " << min_val << " W" << std::endl;
        std::cout << "  Max:  " << max_val << " W" << std::endl;
        
        std::cout << "\nInterpretation:" << std::endl;
        if (mape < 5) std::cout << "  ✅ Excellent: MAPE < 5%" << std::endl;
        else if (mape < 10) std::cout << "  👍 Good: MAPE < 10%" << std::endl;
        else if (mape < 20) std::cout << "  ⚠️  Acceptable: MAPE < 20%" << std::endl;
        else std::cout << "  ❌ Poor: MAPE > 20% - Model needs improvement" << std::endl;
        
        if (r2 > 0.8) std::cout << "  ✅ Excellent: R² > 0.8" << std::endl;
        else if (r2 > 0.6) std::cout << "  👍 Good: R² > 0.6" << std::endl;
        else if (r2 > 0.4) std::cout << "  ⚠️  Moderate: R² > 0.4" << std::endl;
        else std::cout << "  ❌ Poor: R² < 0.4 - Model doesn't explain variance well" << std::endl;
        std::cout << "========================================\n" << std::endl;
    }
    
    void saveToFile(const std::string& filename) const {
        std::ofstream file(filename);
        if (file.is_open()) {
            file << "MAE,MAE,RMSE,RMSE,MAPE,MAPE,R2,R2,Correlation,Correlation\n";
            file << "Value (W)," << mae << ",Value (W)," << rmse << ",Value (%)," << mape 
                 << ",Score," << r2 << ",Score," << correlation << "\n";
            file.close();
            std::cout << "✅ Metrics saved to: " << filename << std::endl;
        }
    }
};

SC_MODULE(MLGenerator) {
    // Ports
    sc_out<double> out_power;
    sc_in<bool> clk;
    
    // Constructor
    SC_CTOR(MLGenerator) 
        : out_power("out_power"), clk("clk"),
          m_predictor("model.onnx"),
          m_simulation_time(0),
          m_hour(12),
          m_day_of_week(2),
          m_save_predictions(true),
          m_save_actual(true) {
        
        // Load normalization parameters
        m_norm_params.loadFromFiles("norm_mean.txt", "norm_std.txt");
        
        // Check if model loaded successfully
        if (!m_predictor.isValid()) {
            SC_REPORT_ERROR("MLGenerator", "Failed to initialize ONNX model");
        }
        
        // Open files for saving predictions and actual values
        if (m_save_predictions) {
            m_prediction_file.open("simulation_predictions.txt");
            if (!m_prediction_file.is_open()) {
                std::cerr << "⚠️  Could not open simulation_predictions.txt for writing" << std::endl;
            }
        }
        
        if (m_save_actual) {
            m_actual_file.open("simulation_actual.txt");
            if (!m_actual_file.is_open()) {
                std::cerr << "⚠️  Could not open simulation_actual.txt for writing" << std::endl;
            }
        }
        
        // Register thread
        SC_THREAD(run);
        sensitive << clk.pos();
        
        // Initialize
        m_output_history.reserve(10000);
        
        SC_REPORT_INFO("MLGenerator", "Module initialized successfully");
    }
    
    // Destructor
    ~MLGenerator() {
        // Close files
        if (m_prediction_file.is_open()) {
            m_prediction_file.close();
            std::cout << "📊 Predictions saved to: simulation_predictions.txt" << std::endl;
        }
        
        if (m_actual_file.is_open()) {
            m_actual_file.close();
            std::cout << "📊 Actual values saved to: simulation_actual.txt" << std::endl;
        }
        
        // Print final metrics
        printSummary();
        calculateAndPrintMetrics();
    }
    
    // Method to load actual data if available
    void loadActualData(const std::string& filename) {
        std::ifstream file(filename);
        if (file.is_open()) {
            double val;
            while (file >> val) {
                m_actual_data.push_back(val);
            }
            file.close();
            std::cout << "✅ Loaded " << m_actual_data.size() << " actual samples from " << filename << std::endl;
        } else {
            std::cout << "⚠️  No actual data file found. Run with --save-actual first." << std::endl;
        }
    }
    
private:
    // Main thread
    void run() {
        wait(); // Initial synchronization
        
        // Initial buffer warm-up with realistic data
        // Using dataset-typical values so the first inference is in-distribution.
        for (int i = 0; i < SEQ_LEN; i++) {
            int hour = (m_hour - SEQ_LEN + i + 24) % 24;
            float temp     = 20.0f + 5.0f  * std::sin(2 * M_PI * (hour - 14) / 24.0f);
            float humidity = 50.0f + 20.0f * std::sin(2 * M_PI * (hour -  6) / 24.0f);
            float wind     =  5.0f +  3.0f * std::sin(2 * M_PI *  hour       / 12.0f);
            float solar    = (hour >= 6 && hour <= 18)
                             ? 800.0f * std::sin(M_PI * (hour - 6) / 12.0f) : 0.0f;
            float rain     = 0.0f;

            // Use dataset mean values for the other zones so the normalised
            // representation is close to zero (in-distribution).
            float zone2 = m_norm_params.mean[5];   // ~15 527 W
            float zone3 = m_norm_params.mean[6];   // ~12 516 W

            m_buffer.update(temp, humidity, wind, solar, rain,
                            zone2, zone3, hour, m_day_of_week,
                            m_norm_params);          // ← pass norm params
        }
        
        while (true) {
            wait(); // Wait for clock edge
            
            // Get buffer data as const reference
            const std::vector<float>& buffer_data = m_buffer.data();
            
            // Perform prediction
            float normalized_prediction = m_predictor.predict(buffer_data);
            
            // Denormalize prediction
            float actual_prediction = m_norm_params.denormalize(normalized_prediction);
            
            // Write output
            out_power.write(actual_prediction);
            
            // Store history for summary
            m_output_history.push_back(actual_prediction);
            
            // Save predictions to file
            if (m_prediction_file.is_open()) {
                m_prediction_file << actual_prediction << std::endl;
            }
            
            // For validation, we can also save simulated actual values
            // In a real system, you'd get these from sensors
            float actual_value = generateActualValue(m_hour, m_day_of_week);
            if (m_actual_file.is_open()) {
                m_actual_file << actual_value << std::endl;
            }
            m_actual_data.push_back(actual_value);
            
            // Update time variables (each step is 10 minutes = 1/6 hour)
            m_simulation_time++;
            if (m_simulation_time % 6 == 0) {  // Each 6 steps = 1 hour
                m_hour = (m_hour + 1) % 24;
                if (m_hour == 0) {
                    m_day_of_week = (m_day_of_week + 1) % 7;
                }
            }
            
            // Generate realistic features for next timestep
            float temp     = 20.0f + 5.0f  * std::sin(2 * M_PI * (m_hour - 14) / 24.0f);
            float humidity = 50.0f + 20.0f * std::sin(2 * M_PI * (m_hour -  6) / 24.0f);
            float wind     =  5.0f +  3.0f * std::sin(2 * M_PI *  m_hour       / 12.0f);
            float solar    = (m_hour >= 6 && m_hour <= 18)
                             ? 800.0f * std::sin(M_PI * (m_hour - 6) / 12.0f) : 0.0f;
            float rain     = 0.0f;

            // FIX: use dataset mean values for zone2/zone3 instead of scaling
            // the current prediction.  Scaling actual_prediction * 0.7 fed a
            // raw (~31 000 W) value into a slot that expects a normalised
            // (~0.0) value, pushing the LSTM far out of its training distribution.
            float zone2_est = m_norm_params.mean[5];   // dataset mean zone2 ~15 527 W
            float zone3_est = m_norm_params.mean[6];   // dataset mean zone3 ~12 516 W

            // Update sliding window — normalisation happens inside update()
            m_buffer.update(temp, humidity, wind, solar, rain,
                            zone2_est, zone3_est, m_hour, m_day_of_week,
                            m_norm_params);              // ← pass norm params
            
            // Periodic logging
            if (m_simulation_time % 100 == 0 && m_simulation_time > 0) {
                std::cout << "[" << sc_time_stamp() << "] "
                          << "Predicted Zone1 Power: " << actual_prediction << " W"
                          << " (Hour: " << m_hour << ", DOW: " << m_day_of_week << ")" << std::endl;
            }
        }
    }
    
    // Generate realistic actual values for validation (simulates ground truth)
    float generateActualValue(int hour, int day_of_week) {
        // Base load
        float base = 21000.0f;
        
        // Daily pattern (higher during day, lower at night)
        float daily_pattern = 3000.0f * std::sin(M_PI * (hour - 6) / 24.0f);
        if (hour < 6 || hour > 20) daily_pattern = -2000.0f;
        if (hour >= 10 && hour <= 18) daily_pattern = 2500.0f;
        
        // Weekend effect (lower on weekends)
        float weekend_effect = (day_of_week >= 5) ? -2000.0f : 0.0f;
        
        // Random variation
        float random_var = (rand() % 1000) - 500;
        
        return base + daily_pattern + weekend_effect + random_var;
    }
    
    // Calculate and print performance metrics
    void calculateAndPrintMetrics() {
        if (m_output_history.empty() || m_actual_data.empty()) {
            std::cout << "⚠️  Not enough data for metrics calculation" << std::endl;
            return;
        }
        
        // Align sizes
        size_t min_size = std::min(m_output_history.size(), m_actual_data.size());
        std::vector<double> predictions(m_output_history.begin(), m_output_history.begin() + min_size);
        std::vector<double> actual(m_actual_data.begin(), m_actual_data.begin() + min_size);
        
        Metrics metrics;
        metrics.calculate(actual, predictions);
        metrics.print();
        metrics.saveToFile("validation_metrics.csv");
        
        // Create a simple report file
        std::ofstream report("validation_report.txt");
        if (report.is_open()) {
            report << "========================================\n";
            report << "ML POWER PREDICTION VALIDATION REPORT\n";
            report << "========================================\n";
            report << "Generated: " << sc_time_stamp() << "\n\n";
            report << "Dataset Statistics:\n";
            report << "  Total predictions: " << min_size << "\n";
            report << "  Mean power: " << metrics.mean_val << " W\n";
            report << "  Std dev: " << metrics.std_val << " W\n";
            report << "  Range: [" << metrics.min_val << ", " << metrics.max_val << "] W\n\n";
            report << "Performance Metrics:\n";
            report << "  MAE:  " << metrics.mae << " W\n";
            report << "  RMSE: " << metrics.rmse << " W\n";
            report << "  MAPE: " << metrics.mape << "%\n";
            report << "  R²:   " << metrics.r2 << "\n";
            report << "  Corr: " << metrics.correlation << "\n\n";
            
            // Add interpretation
            report << "Interpretation:\n";
            if (metrics.mape < 5) report << "  ✅ Excellent: Model predictions are very accurate\n";
            else if (metrics.mape < 10) report << "  👍 Good: Model predictions are reasonably accurate\n";
            else if (metrics.mape < 20) report << "  ⚠️  Acceptable: Model needs improvement\n";
            else report << "  ❌ Poor: Model requires significant improvement\n";
            
            report << "========================================\n";
            report.close();
            std::cout << "✅ Validation report saved to: validation_report.txt" << std::endl;
        }
    }
    
    // Print simulation summary
    void printSummary() const {
        if (m_output_history.empty()) return;
        
        double sum = std::accumulate(m_output_history.begin(), m_output_history.end(), 0.0);
        double mean = sum / m_output_history.size();
        
        auto minmax = std::minmax_element(m_output_history.begin(), m_output_history.end());
        
        double sq_sum = std::accumulate(m_output_history.begin(), m_output_history.end(), 0.0,
            [mean](double acc, double val) { return acc + (val - mean) * (val - mean); });
        double std_dev = std::sqrt(sq_sum / m_output_history.size());
        
        std::cout << "\n========================================" << std::endl;
        std::cout << "SIMULATION SUMMARY" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  Total predictions: " << m_output_history.size() << std::endl;
        std::cout << "  Mean power: " << mean << " W" << std::endl;
        std::cout << "  Std deviation: " << std_dev << " W" << std::endl;
        std::cout << "  Min power: " << *minmax.first << " W" << std::endl;
        std::cout << "  Max power: " << *minmax.second << " W" << std::endl;
        std::cout << "========================================" << std::endl;
    }
    
    // Member variables
    ONNXPredictor m_predictor;
    NormParams m_norm_params;
    SlidingWindowBuffer m_buffer;
    std::vector<double> m_output_history;
    std::vector<double> m_actual_data;
    int m_simulation_time;
    int m_hour;
    int m_day_of_week;
    bool m_save_predictions;
    bool m_save_actual;
    std::ofstream m_prediction_file;
    std::ofstream m_actual_file;
};

// Command line argument parser
struct SimulationConfig {
    double duration_sec = 300000.0;    // 30 seconds default
    double clock_period_ms = 10000.0;  // 10 ms period (100 Hz)
    bool verbose = true;
    bool save_predictions = true;
    bool save_actual = true;
    std::string trace_file = "simulation.vcd";
    std::string actual_data_file = "";
    
    static SimulationConfig parse(int argc, char* argv[]) {
        SimulationConfig config;
        
        for (int i = 1; i < argc; i++) {
            std::string arg = argv[i];
            if (arg == "--duration" && i+1 < argc) {
                config.duration_sec = std::stod(argv[++i]);
            } else if (arg == "--period" && i+1 < argc) {
                config.clock_period_ms = std::stod(argv[++i]);
            } else if (arg == "--quiet") {
                config.verbose = false;
            } else if (arg == "--trace" && i+1 < argc) {
                config.trace_file = argv[++i];
            } else if (arg == "--no-save-predictions") {
                config.save_predictions = false;
            } else if (arg == "--no-save-actual") {
                config.save_actual = false;
            } else if (arg == "--actual-data" && i+1 < argc) {
                config.actual_data_file = argv[++i];
            } else if (arg == "--help") {
                printHelp();
                exit(0);
            } else if (arg == "--validate") {
                std::cout << "\n📊 Running in validation mode..." << std::endl;
            }
        }
        
        return config;
    }
    
    static void printHelp() {
        std::cout << "Usage: ./build/out [options]" << std::endl;
        std::cout << "Options:" << std::endl;
        std::cout << "  --duration <sec>       Simulation duration in seconds (default: 30)" << std::endl;
        std::cout << "  --period <ms>          Clock period in milliseconds (default: 10)" << std::endl;
        std::cout << "  --quiet                Suppress verbose output" << std::endl;
        std::cout << "  --trace <file>         VCD trace file name (default: simulation.vcd)" << std::endl;
        std::cout << "  --no-save-predictions  Don't save predictions to file" << std::endl;
        std::cout << "  --no-save-actual       Don't save simulated actual values" << std::endl;
        std::cout << "  --actual-data <file>   Load actual data for comparison" << std::endl;
        std::cout << "  --help                 Show this help message" << std::endl;
        std::cout << "\nExamples:" << std::endl;
        std::cout << "  ./build/out --duration 60 --period 10" << std::endl;
        std::cout << "  ./build/out --quiet --trace my_trace.vcd" << std::endl;
    }
};

int sc_main(int argc, char* argv[]) {
    // Parse command line arguments
    auto config = SimulationConfig::parse(argc, argv);
    
    // Check if model exists
    std::ifstream model_file("model.onnx");
    if (!model_file.good()) {
        std::cerr << "❌ Error: model.onnx not found!" << std::endl;
        std::cerr << "Please run train_real.py first to generate the model." << std::endl;
        return 1;
    }
    model_file.close();
    
    // Check for normalization files
    std::ifstream norm_file("norm_mean.txt");
    if (!norm_file.good()) {
        std::cerr << "⚠️  Warning: norm_mean.txt not found!" << std::endl;
        std::cerr << "Please run train_real.py to generate normalization parameters." << std::endl;
    }
    norm_file.close();
    
    // Create clock and signals (using SC_MS for milliseconds)
    sc_clock clk("clk", config.clock_period_ms, SC_MS);
    sc_signal<double> power_signal("power_signal");
    
    // Instantiate module
    MLGenerator ml_gen("ml_gen");
    ml_gen.clk(clk);
    ml_gen.out_power(power_signal);
    
    // Load actual data if provided
    if (!config.actual_data_file.empty()) {
        ml_gen.loadActualData(config.actual_data_file);
    }
    
    // Create VCD trace file
    sc_trace_file* tf = nullptr;
    if (!config.trace_file.empty()) {
        tf = sc_create_vcd_trace_file(config.trace_file.c_str());
        sc_trace(tf, clk, "clock");
        sc_trace(tf, power_signal, "zone1_power");
        if (config.verbose) {
            std::cout << "📊 Tracing to: " << config.trace_file << std::endl;
        }
    }
    
    // Print simulation info
    std::cout << "\n========================================" << std::endl;
    std::cout << "ML Power Consumption Simulator" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Configuration:" << std::endl;
    std::cout << "  Duration: " << config.duration_sec << " seconds" << std::endl;
    std::cout << "  Clock period: " << config.clock_period_ms << " ms" << std::endl;
    std::cout << "  Sample rate: " << (1000.0 / config.clock_period_ms) << " Hz" << std::endl;
    std::cout << "  Total samples: " << (config.duration_sec * 1000.0 / config.clock_period_ms) << std::endl;
    std::cout << "  Save predictions: " << (config.save_predictions ? "Yes" : "No") << std::endl;
    std::cout << "  Simulate actual values: " << (config.save_actual ? "Yes" : "No") << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    // Run simulation (using SC_SEC for seconds)
    sc_start(config.duration_sec, SC_SEC);
    
    // Cleanup
    if (tf) {
        sc_close_vcd_trace_file(tf);
        if (config.verbose) {
            std::cout << "\n📊 Trace saved to: " << config.trace_file << std::endl;
        }
    }
    
    std::cout << "\n✅ Simulation completed successfully!" << std::endl;
    
    return 0;
}