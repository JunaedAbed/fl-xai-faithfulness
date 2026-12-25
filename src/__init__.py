import os

# Flower reports anonymous usage to its developers by default. Turn that off, and set it
# here so that it applies before Flower is imported.
os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
