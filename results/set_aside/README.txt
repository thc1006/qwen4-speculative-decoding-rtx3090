Runs set aside. None is part of a phase's results.

l2_20261205_012645: run while testing bench/run_l2.sh interrupt handling,
before phase L2 was registered. Invocation 001 (mmap_lzmoff) completed and its
numbers are quoted in the L2 registration. Invocation 002 (mmap_lzmon) was
interrupted by the TERM after both its tests had written their rows (pp512
2175.05, tg128 118.18); those two values were not printed or read before L2
was registered.

l3_20261205_022717: the first L3 run, stopped by TERM after seven invocations
so that the design could be reviewed before its data. What was seen of it is
stated in the L3 revision in PREREGISTRATION.md.
