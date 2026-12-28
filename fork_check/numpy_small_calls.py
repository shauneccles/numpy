import sys
import threading
import time

import numpy as np

a = np.array([3.0, 1.0, 2.0])
i = np.array([2, 0, 1])
calls = {
    "np.take(a, i)": lambda: np.take(a, i),
    "np.sort(a)": lambda: np.sort(a),
    "np.argmax(a)": lambda: np.argmax(a),
    "np.dot(a, a)": lambda: np.dot(a, a),
    "np.vdot(a, a)": lambda: np.vdot(a, a),  # keeps the GIL
    "a + a": lambda: a + a,  # keeps the GIL for up to 500 elements
}


def time_per_call(func, seconds=0.5):
    n = 0
    start = time.perf_counter()
    while (took := time.perf_counter() - start) < seconds:
        for _ in range(100):
            func()
        n += 100
    return took / n * 1e6


def busy():
    while not stop:
        pass


stop = False
alone = {name: time_per_call(func) for name, func in calls.items()}
thread = threading.Thread(target=busy)
thread.start()
beside = {name: time_per_call(func) for name, func in calls.items()}
stop = True
thread.join()

print(np.__version__, sys.version)
print("microseconds per call   alone   beside a busy thread")
for name in calls:
    print(f"{name:20} {alone[name]:8.1f} {beside[name]:8.1f}")
