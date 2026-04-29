#ifndef HMM_TRANSITION_MATRIX_CLASS_H_
#define HMM_TRANSITION_MATRIX_CLASS_H_

/**************************************************************************************
 *
 * @file hmm_transition_matrix_class.h
 * @author andrei.albu@polito.it
 *
 * @brief Class to represent the transition matrix of a Hidden Markov Model (HMM).
 *
 * Improvements over v1
 * ---------------------
 * 1. No global state – Dataset_information and state sequence are passed in
 *    via calculate_transition_matrix() rather than accessed as globals.
 * 2. Result is returned through an output parameter; the class is stateless
 *    (num_states and Aij are local to the call and written to out_* params).
 * 3. Correct Laplace smoothing – both numerator and denominator receive alpha
 *    consistently so every row sums to exactly 1.0, including all-zero rows.
 * 4. Include guard uses a reserved-identifier-safe form (no leading __).
 * 5. Implementation kept in the header for single-TU projects; add a .cpp and
 *    mark the method `inline` if you include this from multiple translation units.
 *
 **************************************************************************************/

#include "utils/Hidden_Markov_Model/HMM_utils.h"

class HMM_transition_matrix_class
{
public:
    /**
     * @brief Compute the row-normalised transition matrix from a state sequence.
     *
     * @param di          Dataset metadata (num_states, state_to_index mapping).
     * @param states      Ordered sequence of observed state labels.
     * @param out_Aij     Output: NxN row-stochastic transition matrix.
     * @param out_n_states Output: number of states N.
     * @param alpha       Laplace smoothing constant (default 1e-6).
     * @return            true on success, false on any validation failure.
     */
    bool calculate_transition_matrix(
        const Dataset_information&       di,
        const vector<string>&            states,
        vector<vector<double>>&          out_Aij,
        int&                             out_n_states,
        double                           alpha = 1e-6);
};


// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

bool HMM_transition_matrix_class::calculate_transition_matrix(
    const Dataset_information&  di,
    const vector<string>&       states,
    vector<vector<double>>&     out_Aij,
    int&                        out_n_states,
    double                      alpha)
{
    // ---- input validation --------------------------------------------------
    if (!di.valid())
    {
        cerr << "[HMM_Transition_Matrix] Error: Invalid dataset information. "
                "Cannot calculate transition matrix.\n";
        return false;
    }

    if (states.empty())
    {
        cerr << "[HMM_Transition_Matrix] Error: No state data available to "
                "calculate transition matrix.\n";
        return false;
    }

    const int n = di.num_states;

    if (n == 0)
    {
        cerr << "[HMM_Transition_Matrix] Error: Number of states is zero. "
                "Cannot calculate transition matrix. Run CSV reader first.\n";
        return false;
    }

    // ---- count transitions -------------------------------------------------
    // raw_counts[i][j] = number of times state i was followed by state j
    vector<vector<double>> raw_counts(n, vector<double>(n, 0.0));
    // row_totals[i]    = total transitions departing from state i
    vector<double> row_totals(n, 0.0);

    for (size_t t = 0; t + 1 < states.size(); ++t)
    {
        auto ic = di.state_to_index.find(states[t]);
        auto jc = di.state_to_index.find(states[t + 1]);

        if (ic == di.state_to_index.end() || jc == di.state_to_index.end())
        {
            cerr << "[HMM_Transition_Matrix] Warning: State not found in catalogue. "
                 << "Skipping transition '"  << states[t]
                 << "' -> '" << states[t + 1] << "'.\n";
            continue;
        }

        raw_counts[ic->second][jc->second] += 1.0;
        row_totals[ic->second]             += 1.0;
    }

    // ---- Laplace-smoothed normalisation ------------------------------------
    //
    //   P(i -> j) = (count(i,j) + alpha) / (count(i) + n * alpha)
    //
    // This guarantees that every row sums to exactly 1.0, even for states
    // that never appeared as the 'from' state in the sequence (all-zero rows
    // become a uniform distribution over n states).
    //
    vector<vector<double>> Aij(n, vector<double>(n, 0.0));

    for (int i = 0; i < n; ++i)
    {
        const double denom = row_totals[i] + static_cast<double>(n) * alpha;
        for (int j = 0; j < n; ++j)
            Aij[i][j] = (raw_counts[i][j] + alpha) / denom;
    }

    // ---- write outputs -----------------------------------------------------
    out_n_states = n;
    out_Aij      = Aij;

    cout << "[HMM_Transition_Matrix] Transition matrix calculated successfully "
         << "(" << n << " states).\n";

    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            cout << fixed << setprecision(3) << Aij[i][j] << " ";
        cout << "\n";
    }

    return true;
}

#endif // HMM_TRANSITION_MATRIX_CLASS_H_