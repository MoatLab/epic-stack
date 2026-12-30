# Running on FEMU

In the [local examples](tutorial.md), the application and the SSD runtime share a process. With FEMU, the application runs inside a Linux virtual machine (the *guest*), while QEMU runs on the *host* and emulates an NVMe SSD. The application makes the same `epic.Device()` calls, which now send commands to the emulated SSD.

## Prepare the guest

Build [Epic](toolchain.md) and follow the build instructions in `epic-femu/README.md` to compile QEMU. Use Ubuntu 22.04 (x86-64) and Python 3.10 on the host so the guest can run the same binaries. The host needs KVM and enough memory for the guest (16 GiB), flash (16 GiB), and shared device memory (2 GiB).

The guest mounts the parent directory of `epic-stack/` at the same absolute path. Keep the toolchain and any files the guest needs there. Use a trusted guest and share only files it should be able to modify. Uploaded programs run with QEMU's permissions.

Download an Ubuntu 22.04 server cloud image (QCOW2) and set `EPIC_FEMU_BASE_IMAGE` to its path. From `epic-stack/` on the host, install the launcher and create the guest once. Replace `../epic-femu` with the path to your FEMU checkout.

```bash
sudo apt install cloud-image-utils openssh-client
source build/venv/bin/activate
source build/compiler/env.sh
python3 -m pip install -e ../epic-femu/femu-scripts
export EPIC_FEMU_BASE_IMAGE=/path/to/jammy-server-cloudimg-amd64.img
../epic-femu/femu-scripts/epic-image.sh
```

Keep the base image in place. The script creates a disk backed by that image in `../femu-guest/`. Set `EPIC_FEMU_STATE` before creating and running the guest to use another directory.

## Run an ARM program

We'll start with the ARM-only model. On the host, use `epic-opt` to write the processor, memory, and flash configuration to a resource table. The launcher reads this table to configure the emulated SSD.

```bash
epic-opt --csd-model=config/models/arm-only.json --list-resources > build/arm-only.json
python3 -m epic_femu build/arm-only.json
```

The launcher opens a shell in the **guest**. Change to the shared `epic-stack/` directory and build the NVMe transport there. The guest sets `EPIC_NVME_NAMESPACE=/dev/nvme0n1` to direct Epic calls to the emulated drive. Put `.at(flash)` inputs on that drive under `/mnt/epic`. For the tutorial examples, we can do this by setting the temporary directory used by pytest.

```sh
. build/compiler/env.sh
make -C runtime nvme
python3 -m pytest tests/test_examples.py --basetemp=/mnt/epic/tests
exit
```

Each boot creates a fresh filesystem at `/mnt/epic`. Only changes in the shared directory persist. Repeat `make -C runtime nvme` in the guest whenever you rebuild the runtime. To run a single command and shut down automatically, use `python3 -m epic_femu build/arm-only.json -c 'your command'`.

## Replay NPU and NFP kernels

If an execution plan uses near-flash processors (NFPs) or a neural processing unit (NPU), FEMU also needs a recording of the accelerator kernels. We'll use the 32-channel scan from the [local replay example](toolchain.md#record-and-replay-a-call). On the **host**, follow that example to record the scan and save `build/replay.py`. Then start a new guest, passing the resource table and trace from the recording to the VM launcher.

```sh
python3 -m epic_femu build/trace/compile/resources.json build/scan.trace
```

In the **guest**, return to `epic-stack/`. Copy the saved input to the emulated SSD and flush the writes before the script binds the file. The launcher has already supplied the trace to QEMU, so leave the local replay variables unset.

```bash
source build/compiler/env.sh
cp build/trace/file_data.bin /mnt/epic/file_data.bin
sync /mnt/epic/file_data.bin
python3 build/replay.py /mnt/epic/file_data.bin
```

The host CPU runs the code assigned to the SSD's ARM cores. FEMU replays the recorded accelerator computation times and schedules transfers alongside ordinary I/O and garbage collection. Since replay returns the recorded outputs, use the same input and make the calls in the same order as in the recording. To replay the trace from the beginning, restart QEMU.

## Timing and guest restrictions

The guest defaults to eight vCPUs and 16 GiB of RAM. Set `EPIC_FEMU_CPUS` and `EPIC_FEMU_MEMORY` on the host to change these defaults.

The device runs at host wall-clock speed. Reserve one host CPU for each modeled ARM core and each replay thread. Use `EPIC_HOST_REPLAY_THREADS` on the host to choose between 1 and 64 replay threads. The default is 4.

- Vendor commands require `CAP_SYS_ADMIN` in the guest.
- Use one guest process at a time. Unreleased objects persist until QEMU exits.
- The device bypasses the guest page cache. Flush writes before binding a file and release the binding before modifying the file.
- Commands can arrive out of order. Wait for completion before reading results or releasing inputs.
