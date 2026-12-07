# Same explicit compiler/provider authority as native evolution.
include config/lingsheng.mk
override MPICXX := $(SAM_LINGSHENG_MPICXX)
override SCALAPACK_LIBS := $(SAM_LINGSHENG_PROVIDER_LINK)
override BACKEND_FLAGS := -DSAM_LOCAL_MATH_BACKEND_KML=1 -DSAM_LINGSHENG_SCALAPACK_ENABLED=1
.PHONY: measurement-verify-provider
measurement-verify-provider:
	python3 -B ../scripts/verify_measure_provider.py --profile config/lingsheng.mk --receipt provider-receipt.json
all: measurement-verify-provider
$(OBJECTS): | measurement-verify-provider
