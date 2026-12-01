# Explicit LingSheng HPCKit 26.0 RC1 / BiSheng / KML product profile.
#
# This file is an opt-in build authority:
#   make -f Makefile -f config/lingsheng.mk -B sam-lingsheng
# Header presence and ambient loader settings never select this profile.

override SAM_LINGSHENG_COMPILER := /work_ssd/software/HPCKit/26.0.RC1/compiler/bisheng/bin/clang++
override SAM_LINGSHENG_COMPILER_SHA256 := b180178c4f402e08d3be06e0d4eb03f9634ee76f0337fec54ca654088b9c00a6
override SAM_LINGSHENG_MPICXX := /work_ssd/software/HPCKit/26.0.RC1/hmpi/bisheng/release/hmpi/bin/mpicxx
override SAM_LINGSHENG_MPICXX_SHA256 := 5988567f02da4466e68961a9e6f6368a5af0f6abb2a64656b0b5865c17f61f4d
override SAM_LINGSHENG_MPIRUN := /work_ssd/software/HPCKit/26.0.RC1/hmpi/bisheng/release/hmpi/bin/mpirun
override SAM_LINGSHENG_MPIRUN_SHA256 := d07534c2f70e87cfbfd114461fb478f5e0aa6caf526af4544ba06a2347610cf9

override SAM_LINGSHENG_KSCALAPACK := /work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/sve512/libkscalapack_full.so
override SAM_LINGSHENG_KSCALAPACK_SHA256 := 6481a05b8db6c034e31276c4ad6f6abef250393cd22b46be93ff1f3b533b0b45
override SAM_LINGSHENG_KLAPACK := /work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/sve512/libklapack_full.so
override SAM_LINGSHENG_KLAPACK_SHA256 := a0f330c89c575124d77b45443dfad73c66514e617ea964984c77bdbe01999a82
override SAM_LINGSHENG_KBLAS := /work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/sme/kblas/multi/libkblas.so.1.26.0.RC1
override SAM_LINGSHENG_KBLAS_SHA256 := c9b2f040c5b4756d426589956059e3865749cd8751eb3914c57d42a9e84ebf3c
override SAM_LINGSHENG_KSERVICE := /work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/neon/libkservice.so.1.26.0.RC1
override SAM_LINGSHENG_KSERVICE_SHA256 := 48495603f10529ae540fef330e00befb96996a098c2740f36dc0f62a6e2aa8c5

override SAM_LINGSHENG_KML_INCLUDE := /work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/include
override SAM_LINGSHENG_KLAPACK_HEADER := /work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/include/klapack.h
override SAM_LINGSHENG_KLAPACK_HEADER_SHA256 := a79ccbf76a5004391203af8ce653d68c1b6e922503f4ac5a47251e488f89fbc1
override SAM_LINGSHENG_KSCALAPACK_HEADER := /work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/include/kscalapack.h
override SAM_LINGSHENG_KSCALAPACK_HEADER_SHA256 := d63b4a730e8a53142af912293d8a6b0ded8a91e10f841069edaf9be5415fba8a
override SAM_LINGSHENG_QUALIFICATION_EVIDENCE_SHA256 := 4bcc90e12d4ff1da07754227aa5df9b9b4335ebd883dc1bdf94001ec0b94c334
override SAM_LINGSHENG_LINK_MANIFEST_SHA256 := e68cba1979fe7194248ec8fde18068d64d2834767b1646a47ce4d18c4c9d8b74
override SAM_LINGSHENG_PROVIDER_LIBS := \
	$(SAM_LINGSHENG_KSCALAPACK) \
	$(SAM_LINGSHENG_KLAPACK) \
	$(SAM_LINGSHENG_KBLAS) \
	$(SAM_LINGSHENG_KSERVICE)
override SAM_LINGSHENG_PROVIDER_RPATHS := \
	-Wl,-rpath,/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/neon \
	-Wl,-rpath,/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/sve512 \
	-Wl,-rpath,/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/sme/kblas/multi \
	-Wl,-rpath,/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/noarch \
	-Wl,-rpath,/work_ssd/software/HPCKit/26.0.RC1/hmpi/bisheng/release/hmpi/lib \
	-Wl,-rpath,/work_ssd/software/HPCKit/26.0.RC1/compiler/bisheng/lib \
	-Wl,-rpath,/work_ssd/software/HPCKit/26.0.RC1/compiler/bisheng/lib/aarch64-unknown-linux-gnu \
	-Wl,-rpath,/work_ssd/software/soft/tool/hpckit/2026.0.RC1/HPCKit/26.0.RC1/compiler/gcc/lib64
override SAM_LINGSHENG_PROVIDER_LINK := \
	$(SAM_LINGSHENG_PROVIDER_LIBS) $(SAM_LINGSHENG_PROVIDER_RPATHS)

override SAM_LINGSHENG_IDENTITY_CPPFLAGS := \
	-DSAM_PRODUCT_LINGSHENG_PROFILE=1 \
	-DSAM_PRODUCT_PLATFORM_PROFILE=\"lingsheng-hpckit-26.0-rc1-bisheng-kml\" \
	-DSAM_PRODUCT_PLATFORM_ARCHITECTURE=\"aarch64\" \
	-DSAM_PRODUCT_PROVIDER_FAMILY=\"lingsheng-hpckit-kml-complex128-lp64\" \
	-DSAM_PRODUCT_COMPILER_PATH=\"$(SAM_LINGSHENG_COMPILER)\" \
	-DSAM_PRODUCT_COMPILER_SHA256=\"$(SAM_LINGSHENG_COMPILER_SHA256)\" \
	-DSAM_PRODUCT_MPICXX_PATH=\"$(SAM_LINGSHENG_MPICXX)\" \
	-DSAM_PRODUCT_MPICXX_SHA256=\"$(SAM_LINGSHENG_MPICXX_SHA256)\" \
	-DSAM_PRODUCT_MPIRUN_PATH=\"$(SAM_LINGSHENG_MPIRUN)\" \
	-DSAM_PRODUCT_MPIRUN_SHA256=\"$(SAM_LINGSHENG_MPIRUN_SHA256)\" \
	-DSAM_PRODUCT_KSCALAPACK_PATH=\"$(SAM_LINGSHENG_KSCALAPACK)\" \
	-DSAM_PRODUCT_KSCALAPACK_SHA256=\"$(SAM_LINGSHENG_KSCALAPACK_SHA256)\" \
	-DSAM_PRODUCT_KLAPACK_PATH=\"$(SAM_LINGSHENG_KLAPACK)\" \
	-DSAM_PRODUCT_KLAPACK_SHA256=\"$(SAM_LINGSHENG_KLAPACK_SHA256)\" \
	-DSAM_PRODUCT_KBLAS_PATH=\"$(SAM_LINGSHENG_KBLAS)\" \
	-DSAM_PRODUCT_KBLAS_SHA256=\"$(SAM_LINGSHENG_KBLAS_SHA256)\" \
	-DSAM_PRODUCT_KSERVICE_PATH=\"$(SAM_LINGSHENG_KSERVICE)\" \
	-DSAM_PRODUCT_KSERVICE_SHA256=\"$(SAM_LINGSHENG_KSERVICE_SHA256)\" \
	-DSAM_PRODUCT_QUALIFICATION_EVIDENCE_SHA256=\"$(SAM_LINGSHENG_QUALIFICATION_EVIDENCE_SHA256)\" \
	-DSAM_PRODUCT_LINK_MANIFEST_SHA256=\"$(SAM_LINGSHENG_LINK_MANIFEST_SHA256)\"

override SAM_LINGSHENG_HMPI_PREFIX := /work_ssd/software/HPCKit/26.0.RC1/hmpi/bisheng/release/hmpi
override OPAL_PREFIX := $(SAM_LINGSHENG_HMPI_PREFIX)
export OPAL_PREFIX

override CXX := $(SAM_LINGSHENG_COMPILER)
override SAM_STAGE2B4A_MPICXX := $(SAM_LINGSHENG_MPICXX)
override SAM_STAGE2B4B_MPICXX := $(SAM_LINGSHENG_MPICXX)
override MPIEXEC := $(SAM_LINGSHENG_MPIRUN)
override SAM_STAGE2B4B_MPIEXEC := $(SAM_LINGSHENG_MPIRUN)
override SAM_STAGE2B4B_MPI_TIMEOUT := 300s
override OPENMP_FLAGS := -fopenmp
override SAM_KML_INCLUDE_DIR := $(SAM_LINGSHENG_KML_INCLUDE)

override SAM_STAGE2B4B_SCALAPACK_CPPFLAGS := -DSAM_LINGSHENG_SCALAPACK_ENABLED=1
override SAM_STAGE2B4B_SCALAPACK_LIBS := $(SAM_LINGSHENG_PROVIDER_LINK)
override SAM_GENERIC_MPI_PRODUCT_LDLIBS := $(SAM_LINGSHENG_PROVIDER_LINK)

override SAM_LOCAL_MATH_BACKEND := kml
override SAM_LOCAL_MATH_CPPFLAGS := -DSAM_LOCAL_MATH_BACKEND_KML=1
override SAM_LOCAL_MATH_LDLIBS := \
	$(SAM_LINGSHENG_KLAPACK) $(SAM_LINGSHENG_KBLAS) \
	$(SAM_LINGSHENG_KSERVICE) $(SAM_LINGSHENG_PROVIDER_RPATHS)
override SAM_PRODUCT_LOCAL_MATH_CPPFLAGS := \
	-DSAM_LOCAL_MATH_BACKEND_KML=1 $(SAM_LINGSHENG_IDENTITY_CPPFLAGS)
override SAM_PRODUCT_LOCAL_MATH_LDLIBS :=

.PHONY: sam-lingsheng-verify-installed
sam-lingsheng-verify-installed:
	python3 -B tools/production/verify_lingsheng_build_profile.py --verify-installed
