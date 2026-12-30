# Copyright Epic authors. All Rights Reserved.
# SPDX-License-Identifier: MIT

EPIC_COMPILER_BUILD_DIR ?= ../build/compiler
OUT ?= $(EPIC_COMPILER_BUILD_DIR)/runtime

COMMON := -O2 -g -fPIC -MMD -MP -Iinclude
CFLAGS = $(COMMON) -I. -Idevice \
	-isystem device/third_party $(shell pkg-config --cflags glib-2.0 json-c)
LIBS = $(shell pkg-config --libs glib-2.0 json-c) -ldl -lm -lpthread
WARNINGS := -Wall -Wextra -Werror

ACO := $(OUT)/device/third_party/libaco
DEVICE := $(wildcard device/*.c device/bbssd/*.c) $(addprefix device/platform/,nvme.c start.c)
DEVICE_OBJECTS := $(patsubst %.c,$(OUT)/%.o,$(DEVICE)) $(ACO)/aco.o $(ACO)/acosw.o
COMMANDS := $(addprefix host/,objects.c program.c)
# The commands and the device in one process.
OBJECTS := $(DEVICE_OBJECTS) $(patsubst %.c,$(OUT)/%.o,$(COMMANDS) device/platform/inproc.c)
# The device inside an SSD emulator.
EMULATOR_OBJECTS := $(DEVICE_OBJECTS) $(OUT)/device/platform/femu.o
# The commands on the Linux NVMe driver, with the system's liburing.
NVME_OBJECTS := $(patsubst %.c,$(OUT)/nvme/%.o,$(COMMANDS) host/nvme.c)

all: $(OUT)/libepic_rt.so $(OUT)/libepic_record.so $(OUT)/libepic_device.so
nvme: $(OUT)/libepic_nvme.so

$(ACO)/aco.o: WARNINGS :=

$(OUT)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(FLAGS) $(WARNINGS) -c -o $@ $<

$(OUT)/%.o: %.S
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(FLAGS) -c -o $@ $<

$(OUT)/launch_dump.o: ../tools/sim/launch_dump.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(FLAGS) $(WARNINGS) -c -o $@ $<

$(OUT)/libepic_record.so: $(OBJECTS) $(OUT)/launch_dump.o
$(OUT)/libepic_rt.so: $(OBJECTS)
$(OUT)/libepic_rt.so $(OUT)/libepic_record.so:
	$(CC) $(FLAGS) -shared -o $@ $^ $(LIBS)

$(OUT)/libepic_device.so: $(EMULATOR_OBJECTS) device/exports.map
	$(CC) $(FLAGS) -shared -Wl,--version-script=device/exports.map -o $@ $(EMULATOR_OBJECTS) $(LIBS)

$(OUT)/nvme/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(COMMON) $(FLAGS) $(WARNINGS) -c -o $@ $<

$(OUT)/libepic_nvme.so: $(NVME_OBJECTS)
	$(CC) $(FLAGS) -shared -o $@ $^ -luring

-include $(OUT)/launch_dump.d $(OBJECTS:.o=.d) $(EMULATOR_OBJECTS:.o=.d) $(NVME_OBJECTS:.o=.d)

.PHONY: all nvme
