include config/lingsheng.mk
override MPICXX := $(SAM_LINGSHENG_MPICXX)
override SCALAPACK_LIBS := $(SAM_LINGSHENG_PROVIDER_LINK)
override BACKEND_FLAGS := -DSAM_LOCAL_MATH_BACKEND_KML=1 -DSAM_LINGSHENG_SCALAPACK_ENABLED=1
include tools/sam_integrated/module-context.mk
