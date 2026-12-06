# syntax=docker/dockerfile:1
FROM rust:bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/

FROM build AS build-cpu
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/src/target,sharing=locked \
    cargo build --locked --release -p frink-server \
    && install -D target/release/frink-server /out/frink-server

FROM build AS build-cuda
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/src/target,sharing=locked \
    cargo build --locked --release -p frink-server --features cuda \
    && install -D target/release/frink-server /out/frink-server

FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04 AS cuda
# Frink uses NVRTC at runtime. Its loader tries the unversioned name;
# CUDA's runtime package ships only the versioned shared library.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates cuda-nvrtc-12-9 \
    && nvrtc="$(find /usr/local/cuda-12.9/targets -name libnvrtc.so.12 -print -quit)" \
    && test -f "$nvrtc" \
    && ln -s "$nvrtc" /usr/local/lib/libnvrtc.so \
    && ldconfig \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o 10001 -g 10001 /var/lib/frink /models
COPY --from=build-cuda /out/frink-server /usr/local/bin/frink-server
COPY LICENSE /usr/share/doc/frink/LICENSE
ENV FRINK_ADDR=0.0.0.0:8383 FRINK_CUDA=1
WORKDIR /var/lib/frink
USER 10001:10001
EXPOSE 8383
ENTRYPOINT ["frink-server"]

FROM debian:bookworm-slim AS cpu
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o 10001 -g 10001 /var/lib/frink /models
COPY --from=build-cpu /out/frink-server /usr/local/bin/frink-server
COPY LICENSE /usr/share/doc/frink/LICENSE
ENV FRINK_ADDR=0.0.0.0:8383
WORKDIR /var/lib/frink
USER 10001:10001
EXPOSE 8383
ENTRYPOINT ["frink-server"]
