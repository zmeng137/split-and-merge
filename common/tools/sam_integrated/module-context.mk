# Persist flags/provider identity beside each independent module's objects.
.PHONY: integrated-module-force-context
integrated-module-force-context:
$(BUILD)/context: integrated-module-force-context
	@mkdir -p $(BUILD)
	@printf '%s\n' '$(MPICXX) $(FLAGS) $(SCALAPACK_LIBS)' > $@.new
	@cmp -s $@.new $@ || mv $@.new $@
$(OBJECTS): $(BUILD)/context
$(EXE): $(BUILD)/context
