"""
00 - Device query.

Everything in this project is judged against the numbers this script prints.
Read them once, carefully; they are the physical limits you're working inside.
"""
import cupy as cp

props = cp.cuda.runtime.getDeviceProperties(0)
name = props["name"].decode()

# Ada is compute capability 8.9.
cc_major, cc_minor = props["major"], props["minor"]

sm_count = props["multiProcessorCount"]
bus_width = props["memoryBusWidth"]           # bits
mem_clock_khz = props["memoryClockRate"]      # kHz

# GDDR6 is double-data-rate: two transfers per clock.
theoretical_bw = mem_clock_khz * 1e3 * 2 * (bus_width / 8) / 1e9

print(f"Device                : {name}")
print(f"Compute capability    : {cc_major}.{cc_minor}")
print(f"SMs                   : {sm_count}")
print(f"Global memory         : {props['totalGlobalMem'] / 1024**3:.1f} GiB")
print(f"Memory bus            : {bus_width}-bit @ {mem_clock_khz/1e6:.2f} GHz")
print(f"Theoretical bandwidth : {theoretical_bw:.1f} GB/s   <-- roofline ceiling")
print()
print(f"Shared mem / block    : {props['sharedMemPerBlock'] / 1024:.0f} KiB")
print(f"Shared mem / SM       : {props['sharedMemPerMultiprocessor'] / 1024:.0f} KiB")
print(f"Registers / block     : {props['regsPerBlock']}")
print(f"Max threads / block   : {props['maxThreadsPerBlock']}")
print(f"Max threads / SM      : {props['maxThreadsPerMultiProcessor']}")
print(f"Warp size             : {props['warpSize']}")
print(f"L2 cache              : {props['l2CacheSize'] / 1024**2:.0f} MiB")
