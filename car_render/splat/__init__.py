"""Cameras -> 3D scene -> chase-view render.

Nothing is imported here on purpose: the worker side runs in the DrivingForward
environment, which has neither OpenCV nor the main environment's PyTorch.
"""
