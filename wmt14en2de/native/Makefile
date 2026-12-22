# Invoke from the project directory. Only KenLM scoring links against Moses.
CXX ?= g++
PYTHON ?= python
OUT ?= work/native
MOSES ?= work/tools/moses
MOSES_LIB ?= $(firstword $(wildcard $(MOSES)/moses/bin/*/release/link-static/threading-multi/libmoses.a))
COMMON = -O3 -ffp-contract=off -fopenmp
BOOST_LIB_DIRS = $(if $(BOOST_ROOT),$(wildcard $(BOOST_ROOT)/lib $(BOOST_ROOT)/lib64))
BOOST_FLAGS = $(if $(BOOST_ROOT),-I$(BOOST_ROOT)/include) \
    $(foreach dir,$(BOOST_LIB_DIRS),-L$(dir) -Wl,-rpath,$(abspath $(dir)))
LIBS = -pthread -lz -lbz2 -llzma
FITS = index catalog continuations extract dictionary table orientation examples estimate priors
SCORES = compose local likelihood matching window news ballots.so risk.so

.PHONY: all fit score check
all: fit score
fit: $(addprefix $(OUT)/,$(FITS))
score: $(addprefix $(OUT)/,$(SCORES))

# The offline fixtures exercise the estimators and vote counters without KenLM.
check: fit $(OUT)/ballots.so $(OUT)/risk.so
	NATIVE="$(OUT)" PYTHON="$(PYTHON)" "$(PYTHON)" -m unittest -v

$(OUT):
	mkdir -p $@

$(OUT)/%: native/%.cpp $(wildcard native/*.hpp) | $(OUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $(COMMON) -Wall -Wextra $< $(LDFLAGS) -o $@

$(OUT)/%.so: native/%.cpp | $(OUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O3 -fPIC -shared $< $(LDFLAGS) -o $@

$(OUT)/news: VARIANT = -DNEWS
$(OUT)/news $(OUT)/window: native/window.cpp $(MOSES_LIB) | $(OUT)
	@test -f "$(MOSES_LIB)" || { echo "Missing libmoses.a. Run bash build.sh work/tools or set MOSES to a built Moses tree." >&2; exit 1; }
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(BOOST_FLAGS) -std=c++14 $(COMMON) \
	    -DKENLM_MAX_ORDER=6 $(VARIANT) -isystem $(MOSES) $< $(LDFLAGS) \
	    $(MOSES_LIB) -lboost_thread -lboost_system $(LIBS) -o $@
