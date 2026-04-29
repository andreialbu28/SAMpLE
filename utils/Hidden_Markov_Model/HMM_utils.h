#ifndef __UTILS_H__ 
#define __UTILS_H__

/****************************************************************************
 * @file utils.h
 * @author andrei.albu@polito.it
 * 
 * 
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


struct Measurement_Data
{
    string timestamp; 
    double voltage = 0.0; 
    double current = 0.0; 
    double power = 0.0; 
    string status; 
};

struct Dataset_information
{
    // Column layout 
    int column_timestamp = -1;
    int column_voltage = -1;
    int column_current = -1;
    int column_power = -1;
    int column_status = -1;

    char delimiter = ';';

    // State catalogue
    vector<string> unique_states; // sorted vector of unique states in the dataset =  { AtWork, etc.}
    map<string, int> state_to_index; // mapping from state name to index in the unique_states vector = { "AtWork" : 0, etc.}
    int num_states = 0; // number of unique states in the dataset

    // Power statistics 
    double power_min = 0.0; 
    double power_max = 0.0; 
    double power_mean = 0.0; 

    // per-state average power consumption
    map<string,int> state_avg_power; 
    map<string,int> state_min_power; 
    map<string,int> state_max_power; 

    // timing
    double timestep_seconds = 0.0; 

    bool powers_ref_empty = true; // flag to indicate if the state power reference values are empty (i.e., not computed yet)
    bool valid() const
    {
        return column_status >= 0 && num_states > 0 && !powers_ref_empty;
    }

    
};


// Global data vectors (populated by CSV reader class in @file utils/csv_reader_class.h)

vector<string> timestamps;
vector<double> voltages;
vector<double> currents;
vector<double> powers;
vector<string> states;
vector<Measurement_Data> measurements; // vector of structs, each struct contains all the data for a single measurement (timestamp, voltage, current, power, status)


// Global descriptor 
Dataset_information dataset_info; // struct containing all the information about the dataset (column layout, state catalogue, power statistics, etc.)


// transition matrix of the HMM, represented as a 2D vector (matrix) of doubles, where transition_matrix[i][j] is the probability of transitioning from state i to state j
int num_states = 0;
vector<vector<double>> Aij;

#endif /* __UTILS_H__ */