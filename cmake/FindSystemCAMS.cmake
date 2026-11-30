# FindSystemCAMS
# --------------
# Locates SystemC and SystemC-AMS (both are needed by SAMpLE).
#
# Hints (CMake or environment variables): SYSTEMC_HOME, SYSTEMC_AMS_HOME.
# Search order: hints, <SAMpLE>/deps/{systemc,systemc-ams}, /usr/local/systemc[-ams],
# /opt/systemc[-ams], then the system directories.
#
# Imported targets: SystemC::systemc, SystemC::systemc-ams

foreach(_v SYSTEMC_HOME SYSTEMC_AMS_HOME)
  if(NOT ${_v} AND DEFINED ENV{${_v}})
    set(${_v} "$ENV{${_v}}")
  endif()
endforeach()

set(_sample_deps "${CMAKE_CURRENT_LIST_DIR}/../deps")

# SystemC-AMS must use the SystemC it was built against, so the dedicated
# install prefixes are searched before the system directories.
set(_sc_prefixes ${SYSTEMC_HOME} ${_sample_deps}/systemc /usr/local/systemc /opt/systemc)
set(_ams_prefixes ${SYSTEMC_AMS_HOME} ${_sample_deps}/systemc-ams /usr/local/systemc-ams /opt/systemc-ams)

find_path(SystemC_INCLUDE_DIR systemc.h
  HINTS ${_sc_prefixes} PATH_SUFFIXES include)
find_library(SystemC_LIBRARY NAMES systemc
  HINTS ${_sc_prefixes} PATH_SUFFIXES lib-linux64 lib lib64)

find_path(SystemCAMS_INCLUDE_DIR systemc-ams.h
  HINTS ${_ams_prefixes} PATH_SUFFIXES include)
find_library(SystemCAMS_LIBRARY NAMES systemc-ams
  HINTS ${_ams_prefixes} PATH_SUFFIXES lib-linux64 lib lib64)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(SystemCAMS
  REQUIRED_VARS SystemC_LIBRARY SystemC_INCLUDE_DIR SystemCAMS_LIBRARY SystemCAMS_INCLUDE_DIR)

if(SystemCAMS_FOUND)
  find_package(Threads REQUIRED)
  if(NOT TARGET SystemC::systemc)
    add_library(SystemC::systemc UNKNOWN IMPORTED)
    set_target_properties(SystemC::systemc PROPERTIES
      IMPORTED_LOCATION "${SystemC_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${SystemC_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES Threads::Threads)
  endif()
  if(NOT TARGET SystemC::systemc-ams)
    add_library(SystemC::systemc-ams UNKNOWN IMPORTED)
    set_target_properties(SystemC::systemc-ams PROPERTIES
      IMPORTED_LOCATION "${SystemCAMS_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${SystemCAMS_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES SystemC::systemc)
  endif()
endif()
mark_as_advanced(SystemC_INCLUDE_DIR SystemC_LIBRARY SystemCAMS_INCLUDE_DIR SystemCAMS_LIBRARY)
