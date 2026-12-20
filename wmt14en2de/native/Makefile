# Invoke from the project directory. Only KenLM scoring links against Moses.
CXX ?= g++
OUT ?= work/native
MOSES ?= work/tools/moses
MOSES_LIB ?= $(firstword $(wildcard $(MOSES)/moses/bin/*/release/link-static/threading-multi/libmoses.a))
COMMON = -O3 -ffp-contract=off -fopenmp
LIBS = -pthread -lz -l:libbz2.so.1.0 -l:liblzma.so.5
FITS = index catalog continuations extract dictionary table orientation examples estimate priors
SCORES = compose local likelihood matching window news ballots.so risk.so

.PHONY: all fit score check
all: fit score
fit: $(addprefix $(OUT)/,$(FITS))
score: $(addprefix $(OUT)/,$(SCORES))

# The offline fixtures exercise the estimators and vote counters without KenLM.
check: fit $(OUT)/ballots.so $(OUT)/risk.so
	NATIVE="$(OUT)" python -m unittest -v

$(OUT):
	mkdir -p $@

$(OUT)/%: native/%.cpp $(wildcard native/*.hpp) | $(OUT)
	$(CXX) -std=c++17 $(COMMON) -Wall -Wextra $< -o $@

$(OUT)/%.so: native/%.cpp | $(OUT)
	$(CXX) -std=c++17 -O3 -fPIC -shared $< -o $@

$(OUT)/news: VARIANT = -DNEWS
$(OUT)/news $(OUT)/window: native/window.cpp $(MOSES_LIB) | $(OUT)
	@test -f "$(MOSES_LIB)" || { echo "Missing libmoses.a. Run bash build.sh work/tools or set MOSES to a built Moses tree." >&2; exit 1; }
	$(CXX) -std=c++14 $(COMMON) -DKENLM_MAX_ORDER=6 $(VARIANT) -isystem $(MOSES) $< \
	    $(MOSES_LIB) -lboost_thread -lboost_system $(LIBS) -o $@
