.PHONY: integrated-print-sources
integrated-print-sources:
	@printf '%s\n' $(sort $(SAM_LINGSHENG_PRODUCT_SOURCES) $(SAM_LINGSHENG_VALIDATION_CONTEXT_SOURCES) sam_lingsheng/validation/io_observer.cc)
