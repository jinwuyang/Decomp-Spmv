GENCODE = arch=compute_120,code=sm_120

.PHONY: all clean cleanall

ifneq ($(filter cleanall,$(MAKECMDGOALS)),)
ifneq ($(words $(MAKECMDGOALS)),1)
$(error cleanall must be run alone)
endif
else
ifeq ($(filter $(PRECISION),32 64),)
$(error PRECISION must be 32 or 64, got '$(PRECISION)')
endif

ifeq ($(filter $(GENERALIZE_SYMMETRY),0 1),)
$(error GENERALIZE_SYMMETRY must be 0 or 1, got '$(GENERALIZE_SYMMETRY)')
endif
endif

# Source and build directories
SRC_DIR = src
EXEC_DIR = executables

# Variables
C_FLAGS = -O3 -I ./include -I $(SRC_DIR) -DPRECISION=$(PRECISION) -DGENERALIZE_SYMMETRY=$(GENERALIZE_SYMMETRY)

FULL_BUILD ?= 0
CORE_ALGORITHMS_ONLY ?= $(if $(filter 1,$(FULL_BUILD)),0,1)
ifeq ($(CORE_ALGORITHMS_ONLY),1)
C_FLAGS += -DCSR_DTANS_CORE_ALGORITHMS_ONLY=1
endif

BUILD_DIR = build/$(PRECISION)_$(GENERALIZE_SYMMETRY)
BIN_DIR = bin/$(PRECISION)_$(GENERALIZE_SYMMETRY)

CXX = g++
CXXFLAGS = $(C_FLAGS) -Wall -Wextra -march=native -std=c++23 -pthread -I /usr/local/cuda/include
CU = /usr/local/cuda/bin/nvcc
CUFLAGS = $(C_FLAGS) -std=c++20 -DNDEBUG -gencode $(GENCODE) -Xptxas -O3,-v
LDFLAGS = -pthread -lcusparse -lcudart -ltbb -L /usr/local/cuda/lib64

# Find all .cpp files in the source directory
CXXSRCS := $(shell find $(SRC_DIR) -name '*.cpp' ! -path '$(SRC_DIR)/$(EXEC_DIR)/*')
# Find all .hpp files in the source directory
CXXHDRS := $(shell find $(SRC_DIR) -name '*.hpp') $(shell find include/fast_matrix_market/ -name '*.hpp')
# Find all .cu files in the source directory
CUSRCS := $(shell find $(SRC_DIR) -name '*.cu')

CORE_DISABLED_CXXSRCS := \
	$(SRC_DIR)/CSR-dtANS/rank_row_delta_matrix.cpp \
	$(SRC_DIR)/CSR-dtANS/simple_csr_matrix.cpp \
	$(SRC_DIR)/CSR-dtANS/kernel/rank_row_delta_kernel_MV.cpp \
	$(SRC_DIR)/CSR-dtANS/kernel/simple_csr_kernel_MV.cpp

CORE_DISABLED_CUSRCS := \
	$(SRC_DIR)/CSR-dtANS/kernel/rank_row_delta_kernel_MV.cu \
	$(SRC_DIR)/CSR-dtANS/kernel/simple_csr_kernel_MV.cu

CORE_STUB_CXXSRC := $(SRC_DIR)/CSR-dtANS/disabled_algorithm_stubs.cpp

ifeq ($(CORE_ALGORITHMS_ONLY),1)
CXXSRCS := $(filter-out $(CORE_DISABLED_CXXSRCS),$(CXXSRCS))
CUSRCS := $(filter-out $(CORE_DISABLED_CUSRCS),$(CUSRCS))
else
CXXSRCS := $(filter-out $(CORE_STUB_CXXSRC),$(CXXSRCS))
endif
# Find all .cuh files in the source directory
CUHDRS := $(shell find $(SRC_DIR) -name '*.cuh')
# Find all .h files in the source directory
SHRDHDRS := $(shell find $(SRC_DIR) -name '*.h')
# Create a list of object files in the build directory
CXXOBJS := $(CXXSRCS:$(SRC_DIR)/%.cpp=$(BUILD_DIR)/%.cpp.o)
CUOBJS := $(CUSRCS:$(SRC_DIR)/%.cu=$(BUILD_DIR)/%.cu.o)

# Executable name
TARGETSRCS = $(wildcard $(SRC_DIR)/$(EXEC_DIR)/*.cpp)
TARGETOBJS = $(TARGETSRCS:$(SRC_DIR)/%.cpp=$(BUILD_DIR)/%.cpp.o)
TARGETS = $(TARGETSRCS:$(SRC_DIR)/$(EXEC_DIR)/%.cpp=$(BIN_DIR)/%)

.PRECIOUS: $(CXXOBJS) $(CUOBJS) $(TARGETOBJS)

# Default target
all: $(TARGETS)

# Link object files to create the executables
$(BIN_DIR)/%: $(CXXOBJS) $(CUOBJS) $(BUILD_DIR)/$(EXEC_DIR)/%.cpp.o Makefile
	@mkdir -p $(@D)
	$(CXX) $(CXXOBJS) $(CUOBJS) $(BUILD_DIR)/$(EXEC_DIR)/$*.cpp.o -o $@ $(LDFLAGS)

# Compile source files to object files
$(BUILD_DIR)/%.cpp.o: $(SRC_DIR)/%.cpp $(CXXHDRS) $(SHRDHDRS) Makefile
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.cu.o: $(SRC_DIR)/%.cu $(CUHDRS) $(SHRDHDRS) Makefile
	@mkdir -p $(@D)
	$(CU) $(CUFLAGS) -c $< -o $@

# Clean up build artifacts
clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)

cleanall:
	rm -rf build bin
