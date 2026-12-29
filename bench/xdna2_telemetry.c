#define _POSIX_C_SOURCE 200809L
/* Read-only Linux amdxdna UAPI diagnostics; no profiling or driver changes. */
#include <drm/amdxdna_accel.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <unistd.h>

static int info(int fd, unsigned param, void *payload, unsigned size, const char *label) {
  struct amdxdna_drm_get_info arg = {.param = param, .buffer_size = size, .buffer = (uintptr_t)payload};
  if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &arg) == 0) return 0;
  perror(label);
  return -1;
}

int main(int argc, char **argv) {
  if (argc > 3) {
    fprintf(stderr, "usage: %s [ACCEL_DEVICE [CONTEXT_PID]]\n", argv[0]);
    return 2;
  }
  const char *path = argc > 1 ? argv[1] : "/dev/accel/accel0";
  long pid = 0;
  if (argc == 3) {
    char *end = NULL;
    pid = strtol(argv[2], &end, 10);
    if (pid < 1 || *end != '\0') return 2;
  }
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    perror(path);
    return 1;
  }
  int failures = 0;
  struct amdxdna_drm_query_firmware_version fw = {0};
  if (info(fd, DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, &fw, sizeof(fw), "firmware") == 0)
    printf("firmware=%u.%u.%u.%u\n", fw.major, fw.minor, fw.patch, fw.build);
  else ++failures;
  struct amdxdna_drm_query_aie_metadata aie = {0};
  if (info(fd, DRM_AMDXDNA_QUERY_AIE_METADATA, &aie, sizeof(aie), "aie metadata") == 0)
    printf("array_cols=%u array_rows=%u core_start=%u core_rows=%u mem_rows=%u shim_rows=%u version=%u.%u\n",
           aie.cols, aie.rows, aie.core.row_start, aie.core.row_count, aie.mem.row_count, aie.shim.row_count,
           aie.version.major, aie.version.minor);
  else ++failures;
  struct amdxdna_drm_query_clock_metadata clocks = {0};
  if (info(fd, DRM_AMDXDNA_QUERY_CLOCK_METADATA, &clocks, sizeof(clocks), "clock metadata") == 0)
    printf("mp_npu_clock_mhz=%u h_clock_mhz=%u\n", clocks.mp_npu_clock.freq_mhz, clocks.h_clock.freq_mhz);
  else ++failures;
  struct amdxdna_drm_get_power_mode power = {0};
  if (info(fd, DRM_AMDXDNA_GET_POWER_MODE, &power, sizeof(power), "power mode") == 0)
    printf("configured_power_mode=%u\n", power.power_mode);
  else ++failures;
  struct amdxdna_drm_query_sensor sensor = {0};
  if (info(fd, DRM_AMDXDNA_QUERY_SENSORS, &sensor, sizeof(sensor), "sensor") == 0)
    printf("sensor_label=%.64s input=%u average=%u unit=%.16s decimal_exponent=%d type=%u\n",
           sensor.label, sensor.input, sensor.average, sensor.units, sensor.unitm, sensor.type);
  else ++failures;
  struct amdxdna_drm_hwctx_entry entries[128] = {0};
  struct amdxdna_drm_get_array args = {.param = DRM_AMDXDNA_HW_CONTEXT_ALL, .element_size = sizeof(entries[0]),
                                      .num_element = 128, .buffer = (uintptr_t)entries};
  if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_ARRAY, &args) != 0) {
    perror("hardware contexts");
    ++failures;
  } else if (args.num_element > 128 || args.element_size != sizeof(entries[0])) {
    fprintf(stderr, "unsupported hardware context array layout (%u items, element size %u)\n",
            args.num_element, args.element_size);
    ++failures;
  } else {
    printf("contexts=%u\n", args.num_element);
    for (unsigned i = 0; pid && i < args.num_element; ++i) {
      const struct amdxdna_drm_hwctx_entry *e = &entries[i];
      if (pid != e->pid) continue;
      printf("context=%u real=%u col=%u width=%u submissions=%llu completions=%llu "
             "migrations=%llu preemptions=%llu suspensions=%llu errors=%llu state=%u frame_exec_time=%u\n",
             e->context_id, e->hwctx_id, e->start_col, e->num_col,
             (unsigned long long)e->command_submissions, (unsigned long long)e->command_completions,
             (unsigned long long)e->migrations, (unsigned long long)e->preemptions,
             (unsigned long long)e->suspensions, (unsigned long long)e->errors, e->state, e->frame_exec_time);
    }
  }
  close(fd);
  return failures != 0;
}
