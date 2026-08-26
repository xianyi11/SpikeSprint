#!/usr/bin/env python3
"""Compatibility entry point for the protocol-corrected frontier plot.

The former implementation hard-coded x=1.1242 ms from compiled FP16 and
y=76.8% from a different eager dense-W4 run. Keeping a second plotting
implementation would risk recreating that hybrid point, so this entry point
delegates to the paired-results plotter.
"""

from plot_final_w4a4_frontier import main


if __name__ == "__main__":
    main()
