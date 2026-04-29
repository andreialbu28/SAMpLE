#ifndef __HMM_TRANSITION_MATRIX_CLASS_H__
#define __HMM_TRANSITION_MATRIX_CLASS_H__

/**************************************************************************************
 * 
 * @file hmm_transition_matrix_class.h
 * @author andrei.albu@polito.it
 * 
 * @brief Class to represent the transition matrix of a Hidden Markov Model (HMM)
 * 
 * Capabilities:
 * - Store the transition probabilities between states in a matrix form
 * - Provide methods to access and manipulate the transition probabilities
 * 
 */

#include "../utils/Hidden_Markov_Model/HMM_utils.h"

class HMM_transition_matrix_class
{
    public: 
        bool calculate_transition_matrix();
};




bool HMM_transition_matrix_class::calculate_transition_matrix()
{   
    const Dataset_information& di = dataset_info; 

    // Check if the dataset information is valid   
    if (!di.valid())
    {
        cerr << "[HMM_Transition_Matrix] Error: Invalid dataset information. Cannot calculate transition matrix." << endl;
        return false; 
    }

    if (states.empty())
    {
        cerr << "[HMM_Transition_Matrix] Error: No state data available to calculate transition matrix." << endl;
        return false; 
    }


    // Get the number of states and check if != 0
    int n = di.num_states; 

    if (n == 0)
    {
        cerr << "[HMM_Transition_Matrix] Error: Number of states is zero. Cannot calculate transition matrix. Run CSV reader first." << endl;
        return false; 
    }

    // declaring the transition matrix as a 2D vector of doubles, initialized with zeros
    vector<vector<double>> transition_matrix(n, vector<double>(n, 0.0)); // initialize transition matrix with zeros
    vector<int> state_counts(n, 0); // vector to count the number of occurrences of each state (for normalization)

    #ifdef DEBUG
        cout << "[HMM_Transition_Matrix] Initializing transition matrix for " << n << " states." << endl;

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                cout << transition_matrix[i][j] << " ";
            }
            cout << endl;
        }
    #endif  

    for (size_t i = 0; i < states.size() - 1; i++)
    {
        auto ic = di.state_to_index.find(states[i]);
        auto jc = di.state_to_index.find(states[i + 1]);

        if(ic == di.state_to_index.end() || jc == di.state_to_index.end())
        {
            cerr << "[HMM_Transition_Matrix] Warning: State not found in state catalogue. Skipping transition from " << states[i] << " to " << states[i + 1] << "." << endl;
            continue; 
        }
        
        transition_matrix[ic->second][jc->second] += 1.0; // increment the count of transitions from state i to state j
        state_counts[ic->second] += 1; // increment the count of occurrences of the from state
    }

    const double epsilon = 1e-6; // small value to avoid division by zero

    // Normalize the transition counts to get probabilities
    for (int i = 0; i < n; i++)
    {
        double row_sum = state_counts[i] + n*epsilon; // total transitions from state i (with epsilon for smoothing)
        for (int j = 0; j < n; j++)
        {
            transition_matrix[i][j] = (transition_matrix[i][j] + epsilon) / row_sum; // add epsilon for smoothing and normalize
        }
    }

    num_states = n;
    Aij = transition_matrix; // store the calculated transition matrix in the class member variable

    cout << "[HMM_Transition_Matrix] Transition matrix calculated successfully." << endl;
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            cout << Aij[i][j] << " ";
        }
        cout << endl;
    }


    return true; 
}

#endif // __HMM_TRANSITION_MATRIX_CLASS_H__