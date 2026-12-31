"""Sample macOS RSS and physical footprint for the server and its direct children."""

import ctypes as ct
import json
import sys
import time


def main(pid):
    # libproc.h and sys/resource.h, RUSAGE_INFO_V0. The buffer size is in bytes,
    # while proc_listchildpids returns the number of children.
    lib = ct.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    children = (ct.c_int * 64)()
    while True:
        count = lib.proc_listchildpids(pid, children, ct.sizeof(children))
        rows = []
        for child in [pid, *children[: max(0, count)]]:
            # UUID (16 bytes), then ten uint64_t values including resident_size
            # and phys_footprint. Sample both counters at the same instant.
            usage = (ct.c_uint64 * 12)()
            if lib.proc_pid_rusage(child, 0, ct.byref(usage)) != 0:
                if child == pid:
                    raise OSError(ct.get_errno(), "Cannot sample API server")
                continue
            rows.append([child, usage[8] / 1024, usage[9] / 1024])
        print(
            json.dumps(
                {
                    "t": time.time_ns() // 1_000_000,
                    "rss": sum(r[1] for r in rows),
                    "footprint": sum(r[2] for r in rows),
                    "rows": rows,
                }
            ),
            flush=True,
        )
        time.sleep(0.5)


if __name__ == "__main__":
    main(int(sys.argv[1]))
