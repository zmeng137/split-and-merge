# Platform-only incremental build identity for the existing measurement target.
.PHONY: sam-x86-measurement-force
sam-x86-measurement-force:
$(BUILD)/compile-context: sam-x86-measurement-force
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(MPICXX) $(FLAGS)' > $@.new
	@$(MPICXX) --version >> $@.new
	@cmp -s $@.new $@ || mv $@.new $@
$(BUILD)/link-context: sam-x86-measurement-force
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(MPICXX) -fopenmp -pthread -Wl,--gc-sections -ldl $(SCALAPACK_LIBS)' > $@.new
	@cmp -s $@.new $@ || mv $@.new $@
$(OBJECTS): $(BUILD)/compile-context
$(EXE): $(BUILD)/link-context
