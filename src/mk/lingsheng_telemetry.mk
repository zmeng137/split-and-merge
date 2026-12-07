# Add production I/O observation to the same public executable and link recipe.
SAM_VALIDATION_IO_OBJECT := $(SAM_LINGSHENG_VALIDATION_DIR)/platforms/lingsheng/validation/io_observer.o
SAM_VALIDATION_IO_WRAP := -Wl,--wrap=pread,--wrap=pwrite,--wrap=MPI_Init_thread,--wrap=MPI_Finalize,--wrap=MPI_File_read_at,--wrap=MPI_File_write_at
SAM_LINGSHENG_LINK_FLAGS += $(SAM_VALIDATION_IO_WRAP)
$(SAM_LINGSHENG_EXE): $(SAM_VALIDATION_IO_OBJECT)
sam-lingsheng-validation-binaries: $(SAM_LINGSHENG_EXE)
-include $(SAM_VALIDATION_IO_OBJECT:.o=.d)
