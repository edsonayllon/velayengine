# The Linux box GameCraft-Bench tasks run in, with Velay's build needs added: the benchmark's
# reference platform (Ubuntu 22.04, Xvfb, xdotool, ffmpeg, Python) plus Rust and Mesa's CPU
# Vulkan driver (lavapipe), since tasks get no GPU.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential pkg-config cmake clang \
        libxkbcommon-dev libxkbcommon-x11-0 libwayland-dev libasound2-dev libudev-dev libdbus-1-dev \
        libx11-dev libxcursor1 libxi6 libxrandr2 libx11-xcb1 \
        mesa-vulkan-drivers libvulkan1 vulkan-tools \
        xvfb xdotool ffmpeg python3 python3-pip time \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/opt/rust CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
# Pinned: cargo 1.100 lays build folders out differently (no target/<profile>/deps), and the
# engine's hot reload of game code looks for the engine's libraries there.
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.1
# The engine's source is mounted at /velay; builds go to a volume so they survive the container.
ENV CARGO_TARGET_DIR=/target
WORKDIR /velay
