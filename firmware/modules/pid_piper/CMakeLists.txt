px4_add_module(
	MODULE modules__pid_piper
	MAIN pid_piper
	COMPILE_FLAGS
		-std=c++17
		-Dtypeof=__typeof__
		-Wno-unused-parameter
		-Wno-sign-compare
	SRCS
		pid_piper_main.cpp
		PID_Piper.cpp
		LSTM.cpp
	INCLUDES
		${CMAKE_CURRENT_SOURCE_DIR}/third_party
		/usr/local/include
		/usr/local/include/eigen3
		/usr/include/eigen3
	MODULE_CONFIG
		pid_piper_params.yaml
	DEPENDS
		mathlib
)
