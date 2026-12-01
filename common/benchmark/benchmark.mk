# Historical development entry: annotate legacy final-state exports with the
# benchmark numerical identity even if continuation is disabled. Recovery
# itself is always present in the production product.
$(SAM_LINGSHENG_BUILD_DIR)/sam_lingsheng/zn_swap_run.o: private SAM_LINGSHENG_PRODUCT_FLAGS += -DSAM_ZN_MATCHED_STATE_BENCHMARK=1
