import threading

import numpy as np

from .common import Benchmark


class SmallInputs(Benchmark):
    """
    Functions on small arrays, alone and while another thread runs Python code.

    If a function releases the GIL, it has to wait for the other thread to get
    it back.
    """
    params = [
        ["take", "putmask", "sort", "argsort", "partition", "lexsort",
         "argmax", "arange", "interp", "correlate", "place", "add.at",
         "add.reduceat"],
        [False, True],
    ]
    param_names = ["func", "busy_thread"]

    def setup(self, func, busy_thread):
        a = np.arange(8.0)[::-1].copy()
        indices = np.arange(8)
        mask = a > 3
        self.func = {
            "take": lambda: np.take(a, indices),
            "putmask": lambda: np.putmask(a, mask, 5.0),
            "sort": lambda: np.sort(a),
            "argsort": lambda: np.argsort(a),
            "partition": lambda: np.partition(a, 3),
            "lexsort": lambda: np.lexsort((a, indices)),
            "argmax": lambda: np.argmax(a),
            "arange": lambda: np.arange(8),
            "interp": lambda: np.interp(a, indices, a),
            "correlate": lambda: np.correlate(a, a[:3]),
            "place": lambda: np.place(a, mask, 5.0),
            "add.at": lambda: np.add.at(a, indices, 1.0),
            "add.reduceat": lambda: np.add.reduceat(a, [0, 4]),
        }[func]

        self.stop = False
        self.thread = None
        if busy_thread:
            self.thread = threading.Thread(target=self.run_python_code)
            self.thread.start()

    def run_python_code(self):
        while not self.stop:
            pass

    def teardown(self, func, busy_thread):
        self.stop = True
        if self.thread is not None:
            self.thread.join()

    def time_1000_calls(self, func, busy_thread):
        # Many calls, so that waiting while the other thread has its turn does
        # not dominate the result.
        func = self.func
        for _ in range(1000):
            func()
