Run while testing bench/run_l2.sh interrupt handling, before phase L2 was
registered. Not part of L2. Invocation 001 (mmap_lzmoff) completed and its
numbers are quoted in the L2 registration. Invocation 002 (mmap_lzmon) was
interrupted by the TERM after both its tests had written their rows (pp512
2175.05, tg128 118.18); those two values were not printed or read before L2
was registered.
