#ifndef VECTOR_OSTREAM_H
#define VECTOR_OSTREAM_H

/******************************************************************************
 * @file    vector_ostream.h
 * @brief   Provide operator<< for std::vector<double> BEFORE SystemC-AMS sees it.
 *
 * Why this file exists
 * --------------------
 * SystemC-AMS instantiates a tracing helper for every sca_tdf::sca_signal<T>
 * (in scams/impl/predefined_moc/tdf/sca_tdf_signal_impl.h ~line 289):
 *
 *     str << current_trace_value;     // current_trace_value is of type T
 *
 * For T = std::vector<double> there is no operator<<, so the build fails
 * even when no tracer is attached.
 *
 * Why it must be included FIRST
 * -----------------------------
 * The error happens at *template instantiation time* of get_current_trace_value().
 * That instantiation is triggered when sca_tdf_signal_impl<vector<double>>
 * is touched (e.g. when sca_signal<vector<double>> is constructed in main).
 * For ADL to find our overload, the operator<< declaration must be visible
 * to the SystemC-AMS implementation header at the point where the template
 * body is parsed — practically: include this fix BEFORE <systemc-ams.h>.
 *
 * The overload is in the GLOBAL namespace because:
 *   - std::vector lives in std and adding overloads to std is undefined
 *     behaviour (per the standard, with a few narrow exceptions);
 *   - operator<< for user types is conventionally placed in the namespace
 *     of the type's "interesting" argument, but here both args are std types,
 *     so global namespace + including this header before SystemC-AMS is the
 *     practical fix.
 *****************************************************************************/

#include <ostream>
#include <vector>

inline std::ostream& operator<<(std::ostream& os,
                                const std::vector<double>& v)
{
    os << "[";
    for (size_t i = 0; i < v.size(); ++i)
    {
        if (i) os << ",";
        os << v[i];
    }
    os << "]";
    return os;
}

#endif // VECTOR_OSTREAM_H