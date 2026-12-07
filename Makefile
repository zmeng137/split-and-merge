# SAM — split-and-merge MPS simulator: convenience entry points.
#
#   make            build the x86 executables      -> build/x86/
#   make install    qualify + install sam-submit   -> build/x86-install/bin/sam-submit
#   make demo       run the example workloads      -> build/demo/
#   make product    generic MPI product build      -> build/product/sam.out (zn-swap-run)
#   make test       portable tests (g++ + python3 only)
#   make test-all   all tests incl. builds and end-to-end goldens (needs MPI + ScaLAPACK)
#   make clean      remove build/
#
# MPI/ScaLAPACK/OpenBLAS are taken from PATH, else from the user-space prefix
# $(SAM_DEPS) (default ~/.cache/sam-deps).

SAM_DEPS ?= $(HOME)/.cache/sam-deps
ifeq ($(shell command -v mpicxx 2>/dev/null),)
ifneq ($(wildcard $(SAM_DEPS)/bin/mpicxx),)
export PATH := $(SAM_DEPS)/bin:$(PATH)
export LD_LIBRARY_PATH := $(SAM_DEPS)/lib$(if $(LD_LIBRARY_PATH),:$(LD_LIBRARY_PATH))
export LIBRARY_PATH := $(SAM_DEPS)/lib$(if $(LIBRARY_PATH),:$(LIBRARY_PATH))
export CPATH := $(SAM_DEPS)/include$(if $(CPATH),:$(CPATH))
endif
endif

JOBS ?= $(shell nproc 2>/dev/null || echo 4)
PREFIX ?= $(CURDIR)/build/x86-install
PYTHON ?= python3

.PHONY: all build install demo product test test-all clean
all: build

build:
	SAM_X86_BUILD_JOBS=$(JOBS) sh scripts/build_x86.sh

install: build
	rm -rf $(PREFIX)
	PYTHONPATH=python $(PYTHON) -B -m sam_x86.install \
	  --circuit build/x86/sam.out --measurement build/x86/sam-measure-bench.out \
	  --qualifier build/x86/sam-qualify.out --build-receipt build/x86/build-receipt.json \
	  --prefix $(PREFIX)

demo:
	@test -x $(PREFIX)/bin/sam-submit || $(MAKE) install
	SAM_PREFIX=$(PREFIX) sh examples/run_demo.sh

product:
	$(MAKE) -C src -f Makefile -f mk/lingsheng_site.mk -f mk/lingsheng_telemetry.mk -j$(JOBS) \
	  sam-lingsheng-validation-binaries \
	  SAM_PRODUCT_LOCAL_MATH_LDLIBS='-llapacke -lopenblas' \
	  SAM_GENERIC_MPI_PRODUCT_LDLIBS='-lscalapack-openmpi -lopenblas'

test:
	$(PYTHON) -B tests/check.py --tier portable

test-all:
	$(PYTHON) -B tests/check.py --tier all

clean:
	rm -rf build
