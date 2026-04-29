#ifndef __UTILS_H__ 
#define __UTILS_H__

/****************************************************************************
 * @file HMM_utils.h
 * @author andrei.albu@polito.it
 * 
 * Global data structures and vectors shared across all HMM modules.
 ****************************************************************************/

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <set>
#include <map>
#include <numeric>
#include <algorithm>
#include <limits>
#include <iomanip>

using namespace std;


// ============================================================================
// Per-row measurement record
// ============================================================================
struct Measurement_Data
{
    string timestamp;
    double voltage = 0.0;
    double current = 0.0;
    double power   = 0.0;
    string status;
};


// ============================================================================
// Dataset descriptor – filled by CSV_reader, read by all TDF modules
// ============================================================================
struct Dataset_information
{
    // Column layout (indices into the CSV; -1 = not present)
    int column_timestamp = -1;
    int column_voltage   = -1;
    int column_current   = -1;
    int column_power     = -1;
    int column_status    = -1;

    char delimiter = ';';

    // State catalogue
    vector<string>      unique_states;   // sorted list of unique state labels
    map<string, int>    state_to_index;  // label -> integer index
    int                 num_states = 0;

    // Global power statistics
    double power_min  = 0.0;
    double power_max  = 0.0;
    double power_mean = 0.0;

    // Per-state power statistics  (double, not int!)
    map<string, double> state_avg_power;
    map<string, double> state_min_power;
    map<string, double> state_max_power;

    // Timing
    double timestep_seconds = 0.0;

    // Flag: false until CSV_reader has successfully filled the stats
    bool powers_ref_empty = true;

    bool valid() const
    {
        return column_status >= 0 && num_states > 0 && !powers_ref_empty;
    }
};


// ============================================================================
// Global data vectors – populated by CSV_reader
// ============================================================================
vector<string>           timestamps;
vector<double>           voltages;
vector<double>           currents;
vector<double>           powers;
vector<string>           states;        // categorical state label per row
vector<Measurement_Data> measurements;  // full per-row records


// ============================================================================
// Global dataset descriptor
// ============================================================================
Dataset_information dataset_info;


// ============================================================================
// HMM transition matrix – populated by HMM_transition_matrix_class
// ============================================================================
int                      num_states = 0;
vector<vector<double>>   Aij;           // Aij[i][j] = P(state j | state i)


#endif /* __UTILS_H__ */